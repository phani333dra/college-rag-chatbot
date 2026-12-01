"""Experimental coordinate-based PDF table reconstruction; not used by ingestion."""

import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterable

import pymupdf


@dataclass(frozen=True)
class CoordinateWord:
    """A word and its page-space bounding box."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str


@dataclass(frozen=True)
class ReconstructedRow:
    """A reconstructed row retaining its source page."""

    page_number: int
    cells: dict[str, str]


@dataclass(frozen=True)
class ReconstructedTable:
    """A detected table, with a raw review fallback when confidence is low."""

    page_number: int
    kind: str
    title: str
    rows: tuple[ReconstructedRow, ...]
    raw_text: str
    requires_review: bool
    review_reasons: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def render(self) -> str:
        if self.requires_review:
            return f"[TABLE REQUIRES REVIEW]\n{self.raw_text}"

        rendered = [self.title] if self.title else []
        rendered.extend(f"Table note: {note}" for note in self.notes)
        for row in self.rows:
            cells = " | ".join(
                f"{name}: {value}"
                for name, value in row.cells.items()
                if value
            )
            rendered.append(f"Page {row.page_number} | {cells}")
        return "\n".join(rendered)


@dataclass(frozen=True)
class ExperimentalPageExtraction:
    """Page text with detected table regions replaced by reconstructed tables."""

    page_number: int
    original_text: str
    ordinary_text: str
    tables: tuple[ReconstructedTable, ...]
    text_before_tables: str = ""
    text_after_tables: str = ""

    @property
    def combined_text(self) -> str:
        parts = [self.ordinary_text] if self.ordinary_text else []
        parts.extend(table.render() for table in self.tables)
        return "\n\n".join(parts)

    @property
    def ordered_text(self) -> str:
        """Render surrounding page text in its original order around tables."""
        if not self.tables:
            return self.ordinary_text
        parts = [
            part
            for part in (
                self.text_before_tables,
                *(table.render() for table in self.tables),
                self.text_after_tables,
            )
            if part
        ]
        return "\n\n".join(parts)


@dataclass(frozen=True)
class _TableCandidate:
    kind: str
    header_y: float
    title_top: float
    title: str
    anchors: dict[str, float]


class ExperimentalTableExtractor:
    """Reconstruct simple fee and scholarship tables using word coordinates.

    The implementation intentionally supports a narrow set of recognizable
    layouts. It preserves the original region and marks uncertain mappings for
    review rather than guessing. It does not participate in production ingestion.
    """

    def extract_pdf(
        self,
        pdf_path: str | Path,
        page_numbers: Iterable[int] | None = None,
    ) -> list[ExperimentalPageExtraction]:
        path = Path(pdf_path)
        requested = set(page_numbers) if page_numbers is not None else None
        results = []
        with pymupdf.open(path) as document:
            for page_number, page in enumerate(document, start=1):
                if requested is not None and page_number not in requested:
                    continue
                words = [
                    CoordinateWord(
                        x0=float(word[0]),
                        y0=float(word[1]),
                        x1=float(word[2]),
                        y1=float(word[3]),
                        text=str(word[4]),
                    )
                    for word in page.get_text("words", sort=True)
                ]
                results.append(
                    self.extract_page(
                        words,
                        page_number=page_number,
                        page_width=float(page.rect.width),
                        original_text=page.get_text("text").strip(),
                    )
                )
        if requested is not None:
            found = {page.page_number for page in results}
            missing = requested - found
            if missing:
                raise ValueError(f"PDF does not contain requested pages: {sorted(missing)}")
        return results

    def extract_page(
        self,
        words: Iterable[CoordinateWord],
        *,
        page_number: int,
        page_width: float,
        original_text: str,
    ) -> ExperimentalPageExtraction:
        """Extract one synthetic or PDF page without changing source files."""
        page_words = sorted(words, key=lambda word: (word.y0, word.x0))
        lines = _group_lines(page_words)
        candidate = _detect_candidate(lines, page_width)
        if candidate is None:
            return ExperimentalPageExtraction(
                page_number=page_number,
                original_text=original_text,
                ordinary_text=_render_lines(lines),
                tables=(),
            )

        if candidate.kind == "scholarship":
            table, bottom = _reconstruct_scholarship(
                page_words,
                lines,
                candidate,
                page_number,
                page_width,
            )
        else:
            table, bottom = _reconstruct_programme_fees(
                page_words,
                lines,
                candidate,
                page_number,
                page_width,
            )

        left, right = page_width * 0.035, page_width * 0.97
        ordinary_lines = [
            line
            for line in lines
            if not (
                candidate.title_top <= _line_y(line) <= bottom
                and any(
                    word.x1 >= left and word.x0 <= right
                    for word in line
                )
            )
        ]
        before_lines = [
            line for line in lines if _line_y(line) < candidate.title_top
        ]
        after_lines = [line for line in lines if _line_y(line) > bottom]
        return ExperimentalPageExtraction(
            page_number=page_number,
            original_text=original_text,
            ordinary_text=_render_lines(ordinary_lines),
            tables=(table,),
            text_before_tables=_render_lines(before_lines),
            text_after_tables=_render_lines(after_lines),
        )


def _detect_candidate(
    lines: list[list[CoordinateWord]],
    page_width: float,
) -> _TableCandidate | None:
    for index, line in enumerate(lines):
        labels = {word.text.lower().strip(".,:") for word in line}
        nearby = [
            word
            for next_line in lines[index : index + 3]
            for word in next_line
        ]
        nearby_labels = {word.text.lower().strip(".,:") for word in nearby}
        anchors = _header_anchors(nearby)
        if (
            {"programmes", "specialisations", "yearly", "tuition", "fees"}
            <= nearby_labels
            and "category" not in labels
        ):
            header_index = next(
                candidate_index
                for candidate_index in range(index, min(index + 3, len(lines)))
                if {"programmes", "specialisations"}
                <= {
                    word.text.lower().strip(".,:")
                    for word in lines[candidate_index]
                }
            )
            header_y = _line_y(lines[header_index])
            title_lines = _preceding_title(lines, header_index, "tuition")
            header_words = [
                word
                for header_line in lines[header_index : header_index + 3]
                for word in header_line
                if header_y - 4 <= _line_y(header_line) <= header_y + 25
            ]
            return _TableCandidate(
                "programme_fees",
                header_y,
                _line_y(title_lines[0]) if title_lines else header_y,
                _render_lines(title_lines),
                _header_anchors(header_words),
            )
        if (
            {"category", "yearly", "tuition", "fees"} <= nearby_labels
        ):
            header_index = next(
                (
                    candidate_index
                    for candidate_index in range(index, min(index + 3, len(lines)))
                    if "category" in {
                        word.text.lower().strip(".,:")
                        for word in lines[candidate_index]
                    }
                ),
                index,
            )
            title_lines = _preceding_title(lines, header_index, "scholarship")
            header_y = _line_y(lines[header_index])
            return _TableCandidate(
                "scholarship",
                header_y,
                _line_y(title_lines[0]) if title_lines else header_y,
                _render_lines(title_lines),
                anchors,
            )
    return None


def _header_anchors(words: list[CoordinateWord]) -> dict[str, float]:
    anchors: dict[str, float] = {}
    labels = {
        "programmes": "programme",
        "specialisations": "specialisation",
        "yearly": "yearly",
        "category": "category",
        "concession": "concession",
        "comments": "comments",
        "remarks": "remarks",
    }
    for word in words:
        key = labels.get(word.text.lower().strip(".,:"))
        if key is not None:
            anchors.setdefault(key, word.x0)
    return anchors


def _preceding_title(
    lines: list[list[CoordinateWord]],
    header_index: int,
    keyword: str,
) -> list[list[CoordinateWord]]:
    lower_bound = max(0, _line_y(lines[header_index]) - 90)
    title_indices = []
    for index, line in enumerate(lines[:header_index]):
        text = _line_text(line).lower()
        if lower_bound <= _line_y(line) and keyword in text:
            title_indices.append(index)
    if not title_indices:
        return []
    first_index = title_indices[0]
    first_y = _line_y(lines[first_index])
    return [
        lines[index]
        for index in range(first_index, header_index)
        if first_y <= _line_y(lines[index]) < _line_y(lines[header_index])
    ]


def _reconstruct_programme_fees(
    words: list[CoordinateWord],
    lines: list[list[CoordinateWord]],
    candidate: _TableCandidate,
    page_number: int,
    page_width: float,
) -> tuple[ReconstructedTable, float]:
    fee_anchor = candidate.anchors.get("yearly")
    if fee_anchor is None:
        return _review_table(
            words, candidate, page_number, "yearly tuition column was not located"
        )

    fee_lines = []
    for line in lines:
        if _line_y(line) <= candidate.header_y:
            continue
        has_currency = any(
            word.x0 >= fee_anchor - 30 and _is_currency_token(word.text)
            for word in line
        )
        has_amount = any(
            word.x0 >= fee_anchor - 30 and _is_amount_token(word.text)
            for word in line
        )
        if has_currency and has_amount:
            fee_lines.append(line)

    if not fee_lines:
        return _review_table(
            words, candidate, page_number, "no tuition amounts were located"
        )

    fee_centers = [_line_y(line) for line in fee_lines]
    data_bottom = fee_centers[-1] + 20
    body_lines = [
        line
        for line in lines
        if candidate.header_y < _line_y(line) <= data_bottom
    ]
    row_words: list[list[CoordinateWord]] = [[] for _ in fee_lines]
    for line in body_lines:
        center = _line_y(line)
        nearest = min(range(len(fee_centers)), key=lambda idx: abs(center - fee_centers[idx]))
        distance = abs(center - fee_centers[nearest])
        left_gap = (
            fee_centers[nearest] - fee_centers[nearest - 1]
            if nearest > 0
            else float("inf")
        )
        right_gap = (
            fee_centers[nearest + 1] - fee_centers[nearest]
            if nearest + 1 < len(fee_centers)
            else float("inf")
        )
        neighbor_gap = min(left_gap, right_gap)
        allowance = (
            35
            if neighbor_gap == float("inf")
            else neighbor_gap * 0.8 + 2
        )
        if distance <= allowance or line is fee_lines[nearest]:
            row_words[nearest].extend(line)

    programme_anchor = candidate.anchors.get("programme", 80.0)
    specialisation_anchor = candidate.anchors.get(
        "specialisation", page_width * 0.62
    )
    rows = []
    reasons = []
    row_centers = []
    for fee_line, grouped_words in zip(fee_lines, row_words, strict=True):
        fee_y = _line_y(fee_line)
        row_centers.append(fee_y)
        programme_words = [
            word for word in grouped_words
            if word.x0 >= programme_anchor - 145
            and word.x0 < specialisation_anchor - 90
            and word.text != "₹"
        ]
        specialisation_words = [
            word for word in grouped_words
            if specialisation_anchor - 90 <= word.x0 < fee_anchor - 30
            and word.text != "₹"
        ]
        fee_words = [
            word for word in fee_line
            if word.x0 >= fee_anchor - 30
        ]
        programme = _render_words(programme_words)
        specialisation = _render_words(specialisation_words)
        yearly_fee = _render_words(fee_words)
        rows.append(
            ReconstructedRow(
                page_number,
                {
                    "programme": programme,
                    "specialisation": specialisation,
                    "yearly_tuition_fee": yearly_fee,
                },
            )
        )

    for index, row in enumerate(rows):
        if row.cells["programme"] or not row.cells["specialisation"]:
            continue
        neighbors = [
            neighbor_index
            for neighbor_index, neighbor in enumerate(rows)
            if neighbor.cells["programme"]
        ]
        if not neighbors:
            reasons.append(
                f"row near y={row_centers[index]:.1f} has no programme association"
            )
            continue
        nearest = min(
            neighbors,
            key=lambda neighbor_index: abs(
                row_centers[index] - row_centers[neighbor_index]
            ),
        )
        distance = abs(row_centers[index] - row_centers[nearest])
        if distance > 35:
            reasons.append(
                f"row near y={row_centers[index]:.1f} is too far from a programme label"
            )
            continue
        rows[index] = ReconstructedRow(
            page_number,
            {
                **row.cells,
                "programme": rows[nearest].cells["programme"],
                "programme_mapping": "adjacent merged programme cell",
            },
        )

    for row, fee_y in zip(rows, row_centers, strict=True):
        if not row.cells["programme"] or not row.cells["yearly_tuition_fee"]:
            reasons.append(f"row near y={fee_y:.1f} has an unmapped programme or fee")

    if not rows:
        reasons.append("no programme fee rows were reconstructed")
    if specialisation_anchor - 90 <= programme_anchor:
        reasons.append("programme and specialisation columns overlap")
    raw_text = _render_lines(body_lines)
    table = ReconstructedTable(
        page_number,
        candidate.kind,
        candidate.title,
        tuple(rows),
        raw_text,
        bool(reasons),
        tuple(reasons),
    )
    return table, data_bottom


def _reconstruct_scholarship(
    words: list[CoordinateWord],
    lines: list[list[CoordinateWord]],
    candidate: _TableCandidate,
    page_number: int,
    page_width: float,
) -> tuple[ReconstructedTable, float]:
    required_anchors = {"category", "yearly", "concession", "comments", "remarks"}
    missing_anchors = required_anchors - candidate.anchors.keys()
    if missing_anchors:
        return _review_table(
            words,
            candidate,
            page_number,
            "scholarship headers are incomplete: "
            + ", ".join(sorted(missing_anchors)),
        )

    category_lines = []
    for line in lines:
        tokens = [word.text.lower().strip(".,:") for word in line]
        if (
            len(tokens) >= 2
            and tokens[0] == "category"
            and tokens[1] in {"a", "b", "c", "d", "e"}
        ):
            category_lines.append(line)

    reasons = []
    if len(category_lines) != 5:
        reasons.append(f"expected five scholarship categories; found {len(category_lines)}")
    if not category_lines:
        return _review_table(
            words, candidate, page_number, *reasons or ("no categories were located",)
        )

    centers = [_line_y(line) for line in category_lines]
    category_tokens = {"category", "a", "b", "c", "d", "e"}
    category_words = [
        word for line in category_lines for word in line
        if word.text.lower().strip(".,:") in category_tokens
    ]
    currency_words = [
        word for word in words
        if candidate.header_y < _line_y([word]) <= centers[-1] + 22
        and _is_money_component(word.text)
        and not word.text.endswith("%")
    ]
    percent_words = [
        word for word in words
        if candidate.header_y < _line_y([word]) <= centers[-1] + 22
        and word.text.endswith("%")
    ]
    comments_anchor = candidate.anchors.get("comments")
    remarks_anchor = candidate.anchors.get("remarks")
    comment_words = [
        word for word in words
        if centers[0] - 4 <= word.y0 <= centers[-1] + 22
        and comments_anchor is not None
        and word.x0 >= comments_anchor - 125
        and (remarks_anchor is None or word.x0 < remarks_anchor - 50)
        and word not in category_words
        and word not in currency_words
        and word not in percent_words
    ]
    remarks_left = [
        word for word in words
        if centers[0] - 4 <= word.y0 <= centers[-1] + 22
        and remarks_anchor is not None
        and word.x0 >= remarks_anchor - 50
        and word not in category_words
        and word not in currency_words
        and word not in percent_words
    ]

    if not currency_words:
        reasons.append("yearly tuition amounts were not located")
    if not percent_words:
        reasons.append("concession percentages were not located")
    boundaries = _scholarship_boundaries(
        category_words,
        currency_words,
        percent_words,
        comment_words,
        remarks_left,
        candidate,
    )
    category_right = max((word.x1 for word in category_words), default=None)
    currency_left = min((word.x0 for word in currency_words), default=None)
    currency_right = max((word.x1 for word in currency_words), default=None)
    percent_left = min((word.x0 for word in percent_words), default=None)
    percent_right = max((word.x1 for word in percent_words), default=None)
    comment_left = min((word.x0 for word in comment_words), default=None)
    comment_right = max((word.x1 for word in comment_words), default=None)
    remarks_min = min((word.x0 for word in remarks_left), default=None)
    if (
        (category_right is not None and currency_left is not None and category_right >= currency_left)
        or (currency_right is not None and percent_left is not None and currency_right >= percent_left)
        or (percent_right is not None and comment_left is not None and percent_right >= comment_left)
        or (comment_right is not None and remarks_min is not None and comment_right >= remarks_min)
    ):
        reasons.append("scholarship data columns overlap horizontally")
    if boundaries is None or any(
        right - left < 15 for left, right in zip(boundaries, boundaries[1:])
    ):
        reasons.append("scholarship column positions overlap or are ambiguous")
        boundaries = None

    rows = []
    for index, line in enumerate(category_lines):
        center = centers[index]
        lower = (
            (centers[index - 1] + center) / 2
            if index > 0 else center - 18
        )
        upper = (
            (center + centers[index + 1]) / 2
            if index + 1 < len(centers) else center + 22
        )
        band = [
            word for word in words
            if lower <= word.y0 <= upper
            and candidate.header_y < word.y0
        ]
        category = _render_words(
            word for word in line if word.text.lower().strip(".,:") in category_tokens
        )
        if boundaries is None:
            yearly_fee = _render_words(
                word for word in band
                if _is_money_component(word.text)
            )
            concession = _render_words(
                word for word in band if word.text.endswith("%")
            )
            comments = ""
            remarks = ""
        else:
            _, cat_fee, fee_pct, pct_comments, comments_remarks, _ = boundaries
            yearly_fee = _render_words(
                word for word in band
                if cat_fee <= word.x0 < fee_pct
                and _is_money_component(word.text)
            )
            concession = _render_words(
                word for word in band
                if fee_pct <= word.x0 < pct_comments and word.text.endswith("%")
            )
            comments = _render_words(
                word for word in band
                if pct_comments <= word.x0 < comments_remarks
                and word not in category_words
                and not _is_money_component(word.text)
                and not word.text.endswith("%")
            )
        if not category or not yearly_fee or not concession:
            reasons.append(f"{category or 'unknown category'} has an unmapped required cell")
        rows.append(
            ReconstructedRow(
                page_number,
                {
                    "programme_group": candidate.title,
                    "scholarship_category": category,
                    "concession": concession,
                    "yearly_tuition_fee": yearly_fee,
                    "comments": comments,
                    "remarks": "",
                },
            )
        )

    bottom = centers[-1] + 22
    raw_lines = [
        line for line in lines
        if candidate.header_y <= _line_y(line) <= bottom
    ]
    table = ReconstructedTable(
        page_number,
        candidate.kind,
        candidate.title,
        tuple(rows),
        _render_lines(raw_lines),
        bool(reasons),
        tuple(dict.fromkeys(reasons)),
        (
            (_render_lines(_group_lines(remarks_left)),)
            if remarks_left
            else ()
        ),
    )
    return table, bottom


def _scholarship_boundaries(
    category_words: list[CoordinateWord],
    currency_words: list[CoordinateWord],
    percent_words: list[CoordinateWord],
    comment_words: list[CoordinateWord],
    remarks_words: list[CoordinateWord],
    candidate: _TableCandidate,
) -> tuple[float, float, float, float, float, float] | None:
    category_right = max((word.x1 for word in category_words), default=None)
    currency_left = min((word.x0 for word in currency_words), default=None)
    currency_right = max((word.x1 for word in currency_words), default=None)
    percent_left = min((word.x0 for word in percent_words), default=None)
    percent_right = max((word.x1 for word in percent_words), default=None)
    comment_left = min((word.x0 for word in comment_words), default=None)
    comment_right = max((word.x1 for word in comment_words), default=None)
    remarks_left = min((word.x0 for word in remarks_words), default=None)
    if any(value is None for value in (category_right, currency_left, currency_right, percent_left)):
        return None

    category_fee = (category_right + currency_left) / 2
    fee_pct = (currency_right + percent_left) / 2
    pct_comments = (
        (percent_right + comment_left) / 2
        if percent_right is not None and comment_left is not None
        else (candidate.anchors["concession"] + candidate.anchors["comments"]) / 2
    )
    comments_remarks = (
        (comment_right + remarks_left) / 2
        if comment_right is not None and remarks_left is not None
        else (candidate.anchors["comments"] + candidate.anchors["remarks"]) / 2
    )
    return (
        0.0,
        category_fee,
        fee_pct,
        pct_comments,
        comments_remarks,
        float("inf"),
    )


def _review_table(
    words: list[CoordinateWord],
    candidate: _TableCandidate,
    page_number: int,
    *reasons: str,
) -> tuple[ReconstructedTable, float]:
    if candidate.kind == "scholarship":
        category_centers = [
            _line_y(line)
            for line in _group_lines(words)
            if len(tokens := [word.text.lower().strip(".,:") for word in line]) >= 2
            and tokens[0] == "category"
            and tokens[1] in {"a", "b", "c", "d", "e"}
        ]
        bottom = max(category_centers, default=candidate.header_y) + 22
    else:
        fee_anchor = candidate.anchors.get("yearly", float("inf"))
        bottom = max(
            (
                word.y1
                for word in words
                if word.y0 > candidate.header_y
                and word.x0 >= fee_anchor - 30
                and _is_currency_token(word.text)
            ),
            default=candidate.header_y + 120,
        ) + 20
    table_words = [
        word for word in words
        if candidate.title_top <= word.y0 <= bottom
    ]
    raw_text = _render_lines(_group_lines(table_words))
    return (
        ReconstructedTable(
            page_number,
            candidate.kind,
            candidate.title,
            (),
            raw_text,
            True,
            tuple(reasons),
        ),
        bottom,
    )


def _group_lines(
    words: list[CoordinateWord],
    tolerance: float = 3.0,
) -> list[list[CoordinateWord]]:
    lines: list[list[CoordinateWord]] = []
    centers: list[float] = []
    for word in sorted(words, key=lambda item: (item.y0, item.x0)):
        center = (word.y0 + word.y1) / 2
        if not lines or abs(center - centers[-1]) > tolerance:
            lines.append([word])
            centers.append(center)
        else:
            lines[-1].append(word)
            centers[-1] = median(
                [(item.y0 + item.y1) / 2 for item in lines[-1]]
            )
    for line in lines:
        line.sort(key=lambda item: item.x0)
    return lines


def _render_lines(lines: Iterable[list[CoordinateWord]]) -> str:
    return "\n".join(text for line in lines if (text := _line_text(line)))


def _line_text(line: list[CoordinateWord]) -> str:
    return _render_words(line)


def _render_words(words: Iterable[CoordinateWord]) -> str:
    lines = _group_lines(list(words))
    return " ".join(
        " ".join(word.text for word in line)
        for line in lines
    ).strip()


def _line_y(line: list[CoordinateWord]) -> float:
    return median([(word.y0 + word.y1) / 2 for word in line])


def _is_amount_token(text: str) -> bool:
    amount = text.removeprefix("₹")
    return (
        bool(re.fullmatch(r"[\d,]+", amount))
        and sum(character.isdigit() for character in amount) >= 3
    )


def _is_currency_token(text: str) -> bool:
    return text == "₹" or text.startswith("₹") and _is_amount_token(text)


def _is_money_component(text: str) -> bool:
    return text == "₹" or _is_amount_token(text)
