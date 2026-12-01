"""Tests for the isolated coordinate-based table extraction experiment."""

from dataclasses import replace

import pytest

from backend.app.services.experimental_table_extraction import (
    CoordinateWord,
    ExperimentalTableExtractor,
)


def word(x: float, y: float, text: str, width: float = 18) -> CoordinateWord:
    return CoordinateWord(x, y, x + width, y + 8, text)


def scholarship_words(*, missing_category: str | None = None) -> list[CoordinateWord]:
    words = [
        word(50, 30, "Equitable"),
        word(112, 30, "Scholarship"),
        word(50, 40, "B.Tech"),
        word(105, 40, "CSE"),
        word(50, 70, "Category"),
        word(135, 70, "Yearly"),
        word(170, 70, "Tuition"),
        word(210, 70, "Fees"),
        word(290, 70, "Concession"),
        word(492, 70, "Comments"),
        word(719, 70, "Remarks"),
    ]
    for index, category in enumerate("ABCDE"):
        y = 100 + index * 40
        words.extend(
            [
                word(56, y, "Category"),
                word(99, y, category),
                word(180, y, "₹"),
                word(188, y, f"{(index + 1) * 10000:,}"),
                word(310, y, f"{90 - index * 15}%"),
                word(369, y, "Cleared"),
                word(420, y, "cutoff"),
            ]
        )
    words.extend(
        [
            word(701, 180, "Fee"),
            word(738, 180, "is"),
            word(755, 180, "per-year"),
        ]
    )
    if missing_category:
        category_index = "ABCDE".index(missing_category)
        amount_text = f"{(category_index + 1) * 10000:,}"
        category_y = 100 + category_index * 40
        words = [
            item for item in words
            if not (item.text == "₹" and item.y0 == category_y)
            and not (item.text == amount_text and item.y0 == category_y)
        ]
    return words


def test_reconstructs_scholarship_categories_currency_and_page_numbers() -> None:
    result = ExperimentalTableExtractor().extract_page(
        scholarship_words(),
        page_number=13,
        page_width=842,
        original_text="Source page text",
    )

    table = result.tables[0]
    assert not table.requires_review
    assert [row.cells["scholarship_category"] for row in table.rows] == [
        f"Category {letter}" for letter in "ABCDE"
    ]
    assert [row.cells["yearly_tuition_fee"] for row in table.rows] == [
        f"₹ {amount:,}" for amount in (10000, 20000, 30000, 40000, 50000)
    ]
    assert all(row.page_number == 13 for row in table.rows)
    assert table.title == "Equitable Scholarship\nB.Tech CSE"
    assert table.notes == ("Fee is per-year",)
    assert all(not row.cells["remarks"] for row in table.rows)


def test_preserves_multiline_programme_names_and_currency_rows() -> None:
    words = [
        word(50, 30, "Yearly"),
        word(100, 30, "Tuition"),
        word(150, 30, "Fees"),
        word(220, 70, "Programmes"),
        word(520, 70, "Specialisations"),
        word(708, 70, "Yearly"),
        word(746, 70, "Tuition"),
        word(735, 82, "Fees"),
        word(90, 100, "Computer"),
        word(150, 100, "Science"),
        word(90, 112, "Engineering"),
        word(175, 112, "(CSE)"),
        word(90, 124, "AI/ML"),
        word(520, 124, "Machine"),
        word(580, 124, "Learning"),
        word(700, 124, "₹"),
        word(715, 124, "400,000"),
    ]

    result = ExperimentalTableExtractor().extract_page(
        words,
        page_number=9,
        page_width=842,
        original_text="Original page text",
    )

    table = result.tables[0]
    assert not table.requires_review
    assert len(table.rows) == 1
    assert "Computer Science Engineering (CSE)" in table.rows[0].cells["programme"]
    assert "AI/ML" in table.rows[0].cells["programme"]
    assert table.rows[0].cells["specialisation"] == "Machine Learning"
    assert table.rows[0].cells["yearly_tuition_fee"] == "₹ 400,000"
    assert table.rows[0].page_number == 9


def test_missing_scholarship_cell_is_marked_for_review_and_keeps_raw_text() -> None:
    result = ExperimentalTableExtractor().extract_page(
        scholarship_words(missing_category="C"),
        page_number=13,
        page_width=842,
        original_text="",
    )

    table = result.tables[0]
    assert table.requires_review
    assert any("Category C" in reason for reason in table.review_reasons)
    assert "Category" in table.raw_text
    assert "[TABLE REQUIRES REVIEW]" in result.combined_text


def test_ambiguous_column_positions_fall_back_to_raw_review_text() -> None:
    words = scholarship_words()
    words = [
        replace(item, x0=105, x1=123)
        if item.text == "₹"
        else replace(item, x0=125, x1=143)
        if item.text in {"10,000", "20,000", "30,000", "40,000", "50,000"}
        else item
        for item in words
    ]

    result = ExperimentalTableExtractor().extract_page(
        words,
        page_number=14,
        page_width=842,
        original_text="",
    )

    assert result.tables[0].requires_review
    assert any(
        "overlap" in reason or "ambiguous" in reason
        for reason in result.tables[0].review_reasons
    )


def test_page_without_table_keeps_ordinary_text() -> None:
    words = [word(60, 60, "Admissions"), word(150, 60, "are"), word(185, 60, "open.")]

    result = ExperimentalTableExtractor().extract_page(
        words,
        page_number=2,
        page_width=842,
        original_text="Admissions are open.",
    )

    assert result.tables == ()
    assert result.ordinary_text == "Admissions are open."
    assert result.combined_text == result.ordinary_text


def test_table_text_is_replaced_not_duplicated_in_combined_output() -> None:
    result = ExperimentalTableExtractor().extract_page(
        scholarship_words(),
        page_number=13,
        page_width=842,
        original_text="Category A ₹ 10,000",
    )

    assert result.combined_text.count("Category A") == 1
    assert "Category A" not in result.ordinary_text


def test_missing_or_unrecognized_column_headers_are_not_guessed() -> None:
    words = scholarship_words()
    words = [item for item in words if item.text != "Concession"]

    result = ExperimentalTableExtractor().extract_page(
        words,
        page_number=13,
        page_width=842,
        original_text="",
    )

    assert len(result.tables) == 1
    assert result.tables[0].requires_review
    assert "concession" in result.tables[0].review_reasons[0]
    assert "Category A" in result.tables[0].raw_text


@pytest.mark.parametrize("page_number", [9, 13, 14])
def test_requested_pdf_page_numbers_are_one_based(page_number: int) -> None:
    table = ExperimentalTableExtractor()
    synthetic = table.extract_page(
        scholarship_words(),
        page_number=page_number,
        page_width=842,
        original_text="",
    )

    assert synthetic.page_number == page_number
    assert all(row.page_number == page_number for row in synthetic.tables[0].rows)
