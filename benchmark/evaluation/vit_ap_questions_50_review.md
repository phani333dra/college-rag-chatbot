# VIT-AP 50-Question Dataset Review

## Dataset summary

- **Dataset:** `../dataset/vit_ap_questions_50.csv`
- **Data rows:** 50
- **Question IDs:** VIT001–VIT050
- **Columns:** The exact 11-column header from `../dataset/question_template.csv`
- **Verification status:** AI-assisted source-page checks only; human review is pending for every row. This report does not claim human verification.

The questions and reference answers were checked against the cited pages in the official VIT-AP PDFs in `../sources/VIT_AP/`. PDF page numbers in the CSV are 1-based physical page indices, not necessarily printed page numbers. PDF text was extracted for inspection; no direct PDF URLs were recorded for these local sources in the source registry, so `source_url` is blank rather than guessed.

## Source coverage and page traceability

| Source title in CSV | Questions | Cited PDF physical pages, in ID order | Source file |
| --- | --- | --- | --- |
| Admission Policy | VIT001–VIT008 (8) | 8, 9, 9, 10, 11, 12, 12, 12 | `VIT-AP-ADMISSION-POLICY.pdf` |
| Hostel Booking, Upgrade, Refund and Withdrawal Policy | VIT009–VIT014 (6) | 1, 1, 2, 2, 3, 4 | `Hostel+Booking-+Withdrawal+and+Refund+Policy.pdf` |
| Students Welfare Policy | VIT015–VIT023 (9) | 3, 4, 4, 5, 7, 6, 8, 8, 5 | `VIT-AP-Students-Welfare-Policy.pdf` |
| Innovation, Start-Up & Incubation Policy | VIT024–VIT029 (6) | 2, 3, 4, 5, 7, 8 | `STARTUP-AND-INCUBATION-POLICY.pdf` |
| Research Promotion Policy | VIT030–VIT034 (5) | 6, 6, 7, 8, 7 | `VIT-AP-University-Research-Promotion-Policy.pdf` |
| Policy on Anti-Ragging | VIT035–VIT040 (6) | 4, 6, 6, 7, 9, 10 | `VIT-AP-Anti-Ragging-Policy.pdf` |
| VIT-AP IT Policy | VIT041–VIT045 (5) | 13, 10, 18, 26, 25 | `IT-Policy.pdf` |
| Intellectual Property Rights Cell Policy and Guidelines | VIT046–VIT048 (3) | 15, 16, 18 | `VIT-AP-University-IPR_Policy-and-Guidelines.pdf` |
| Institutional Code of Professional Ethics | VIT049–VIT050 (2) | 3, 5 | `Professional-Code-of-ethicsE.pdf` |
| **Total** | **50** | | |

Each row has a non-empty reference answer, a matching official-source title, a numeric source page, and the status `AI-assisted source check; human review pending`. Within each source row, the page list maps to the question IDs in the same order. No facts from the registry's browser-saved fees-page snapshot were used.

## Review notes and limitations

- **Admission Policy vintage:** The cited Admission Policy PDF is dated December 2021. Its examination, eligibility, scholarship, and counselling statements describe what that document says; they should not be treated as confirmation of current admissions rules. Human review should check whether the policy has since been superseded before using these as current guidance.
- **Hostel policy vintage:** The cited hostel circular states that its revised policy is effective from academic year 2025–26.
- **Printed versus physical pagination:** `source_page` uses the physical PDF page index. This matters for PDFs whose printed page numbering does not start on physical page 1, including the Anti-Ragging Policy and the IPR Policy.
- **URLs:** The source registry has no direct URLs for the cited local PDFs. The dataset leaves `source_url` blank rather than constructing links.
- **Human review:** All 50 rows require human review, including checks of the policy wording, version relevance, and whether each reference answer is sufficiently precise for a published benchmark.

## Validation checklist

- [x] Exactly 50 data rows, excluding the header
- [x] IDs are unique and span VIT001–VIT050
- [x] Header matches the 11 columns in `dataset/question_template.csv`
- [x] Every row has an answer, source title, numeric page, and `answerable=yes`
- [x] Every citation maps to a supplied VIT-AP PDF and an in-range physical page
- [x] Every row is marked AI-assisted with human review pending
- [x] No SRM AP files or chatbot files were changed
