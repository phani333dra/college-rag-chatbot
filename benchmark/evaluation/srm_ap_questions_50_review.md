# SRM AP 50-Question Dataset Review

## Dataset summary

- **Total questions:** 50
- **ID range:** SRM001–SRM050
- **Pilot rows:** SRM001–SRM010 are retained exactly from
  `dataset/srm_ap_pilot_10.csv`.
- **New rows:** SRM011–SRM050 (40 questions)
- **Human verification:** The 40 new questions have AI-assisted source checks
  only. Human review is pending; they are not marked as human-verified.

## Question counts by category

| Category | Questions |
| --- | ---: |
| admissions | 5 |
| campus_facilities | 2 |
| courses | 17 |
| eligibility | 6 |
| examinations | 1 |
| fees | 4 |
| general_information | 2 |
| placements | 1 |
| policies | 1 |
| research | 3 |
| scholarships | 6 |
| student_support | 1 |
| transport | 1 |
| **Total** | **50** |

## Source coverage

| Source | Questions | Notes |
| --- | ---: | --- |
| Admission Booklet 2026-2027 | 49 | Cited PDF pages are within the 101-page booklet. |
| SRM Common Brochure AW | 1 | SRM010, PDF page 2; image-only and still needs human confirmation. |

The source registry does not contain direct PDF URLs for either SRM AP document,
so the corresponding `source_url` cells are blank rather than guessed. The
registry also does not give a separate publication date for the admission
booklet; its 2026-2027 academic year is part of the document title. The common
brochure is image-based and has no extractable text.

The new booklet citations and key answer evidence were checked against the
cited PDF pages. Fee and acronym text on pages 18, 22, 33, 50, and 86 was also
visually checked where text extraction may be unreliable. The page values in
the CSV refer to PDF page numbers.

## Duplicate and near-duplicate review

No identical question texts were found. Some questions cover related lists but
test separate facts:

- SRM015, SRM026, and SRM035 ask about options for B.Sc. Computer Science,
  Integrated M.Tech. (CSE), and BBA respectively.
- SRM031 and SRM032 cover different ESLA undergraduate degrees (B.A. and
  B.Sc.) and their different subject lists.
- SRM022 and SRM038 cover M.Tech. and MBA admission assessments, respectively.

These related pairs should remain distinct in later benchmark analysis because
their reference answers and cited source facts differ. Review them for possible
retrieval overlap when the benchmark is run.

## Missing or uncertain source details

- No direct download URL is recorded for either SRM AP PDF.
- A separate publication date is not recorded for the admission booklet.
- The common brochure is image-only. Its placement figure in SRM010 remains
  **NEEDS HUMAN CHECK**; confirm the figure and its context against the
  original image before treating it as a gold answer.
- On PDF page 50, the booklet spells the MBA test acronym as **SRMJEEM**.
  SRM038 preserves that source spelling; a human should check whether it is
  intentional before publication.
- SRM041 repeats the booklet's promotional claim that QuTi is home to
  “India's first on-campus Quantum Reference Facility.” The wording is
  attributed to the booklet and should receive human confirmation.
- SRM004 answers only the Class X threshold and does not state the complete
  B.Tech. eligibility criteria. SRM005 is revised to include both scholarship
  programme exclusions and the fee stated on PDF page 10, but remains pending
  human verification; the numeric SRMJEEE cutoff is not stated on that page.

## Questions requiring human verification

- **All new rows, SRM011–SRM050:** Human review is pending. The
  `verified_by` field identifies these as AI-assisted source checks only.
- **SRM010:** Confirm the image-only brochure placement statistic and context.
- **SRM038:** Confirm the source's printed spelling “SRMJEEM.”
- **SRM041:** Confirm the university's “India's first” facility claim.
- **SRM005:** Human verification remains pending after the source-based answer
  revision.

This report records an AI-assisted dataset review, not human verification.
