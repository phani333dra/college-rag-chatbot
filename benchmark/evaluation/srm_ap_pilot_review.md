# SRM AP Pilot Dataset Review

**Dataset reviewed:** `dataset/srm_ap_pilot_10.csv`  
**Review date:** 2026-11-27  
**Review basis:** The cited pages in the SRM AP admission booklet were checked
against the PDF page text. Currency figures on pages 9 and 85–87 were also
checked against page renderings because the extracted rupee glyphs are
inconsistent. The two-page common brochure is image-only; page 2 was inspected
visually, but its placement figure still needs independent human confirmation.
This is an AI-assisted review, not human verification.

## Summary

| Status | Rows |
| --- | --- |
| PASS | 8 |
| NEEDS HUMAN CHECK | 1 |
| REVISED / PENDING HUMAN VERIFICATION | 1 |

The cited page values are PDF page indexes. For the admission booklet, the
footer numbering matches those PDF indexes. The brochure has two PDF pages;
`source_page=2` means its second page.

## Row-by-row findings

| ID | Status | Review |
| --- | --- | --- |
| SRM001 | PASS | **Question/answer:** The location question is clear and answerable. PDF p. 4 states Neerukonda, Mangalagiri Mandal, Guntur District, Andhra Pradesh, between Vijayawada and Guntur. **Citation/title:** PDF p. 4; “Admission Booklet 2026-2027” matches the booklet title. No unsupported answer detail found. |
| SRM002 | PASS | **Question/answer:** Clear and answerable. PDF p. 4 says SEAS consists of 10 departments. **Citation/title:** PDF p. 4; booklet title matches. The answer is concise. |
| SRM003 | PASS | **Question/answer:** Clear and answerable. PDF p. 5 lists the seven named CSE specializations in the answer. **Citation/title:** PDF p. 5; booklet title matches. The table presents these as CSE programme/specialization entries, consistent with the question. |
| SRM004 | PASS | **Question/answer:** The question specifically asks for the Class X threshold, and PDF p. 6 states a minimum 60% aggregate or equivalent grade point in Class X. The answer is supported and appropriately narrow. **Eligibility caution:** This is not the complete B.Tech. eligibility rule: the same page also gives Class XII subject/aggregate criteria, including a separate PCM threshold for some programmes. Do not use this answer alone as a full eligibility summary. |
| SRM005 | REVISED / PENDING HUMAN VERIFICATION | **Question/answer:** The CSV reference answer has been revised and checked against PDF p. 10. It now includes an SRMJEEE rank within the cutoff applicable for the scheme, first-year B.Tech. admission eligibility, mandatory SRMJEEE counselling, and both exclusions: CSE Product Engineering with AI and CSE AI & Future Technologies. The same page states students in those programmes must pay the complete fee of INR 4,60,000; it does not state the numeric SRMJEEE cutoff. **Citation/title:** PDF p. 10 of 101; booklet title matches. This is an AI-assisted source check only; human verification is pending. |
| SRM006 | PASS | **Question/answer:** Clear and answerable. PDF p. 9 lists INR 4,00,000 yearly tuition for the CSE entry without a specialization listed. The table labels the fees subject to revision, which the answer preserves. **Citation/title:** PDF p. 9; booklet title matches. Currency was checked visually as well as against extracted text. |
| SRM007 | PASS | **Question/answer:** Clear and answerable. PDF p. 85’s domestic, one-full-year hostel table lists INR 1,65,000 total payable for a 2-sharing non-AC room: INR 85,000 room rent, INR 70,000 mess charges, and a refundable INR 10,000 caution deposit. The answer includes the relevant revision caveat. **Citation/title:** PDF p. 85; booklet title matches. Currency and table row were visually checked. |
| SRM008 | PASS | **Question/answer:** Clear and answerable. PDF p. 86 lists Vijayawada, Guntur, Tadepalli, Tenali, and Raintree Park as transport locations for dayboarders. **Citation/title:** PDF p. 86; booklet title matches. No unsupported additions found. |
| SRM009 | PASS | **Question/answer:** Clear and answerable. PDF p. 87 prints an application fee of INR 1,400 as non-refundable. **Citation/title:** PDF p. 87; booklet title matches. The fee was checked visually because text extraction does not reliably preserve the rupee glyph. |
| SRM010 | NEEDS HUMAN CHECK | **Question/answer:** The question is clear. The image on PDF p. 2 of the common brochure visibly reports “4500+” job offers, so the answer reflects what the brochure reports; it correctly avoids presenting the figure as independently validated. **Citation/title:** PDF p. 2 is the correct second PDF page. “SRM Common Brochure AW” is the PDF metadata/inventory title; that exact title is not printed as a cover title. **Caution:** The brochure has no extractable text. A human should confirm the figure, its context, and the title label against the original page before this is used as a gold benchmark answer. |

## Potentially sensitive claims

- **Eligibility (SRM004):** The 60% Class X statement is supported, but is only
  one part of B.Tech. eligibility. The booklet also specifies Class XII
  requirements on the same page.
- **Scholarship (SRM005):** The CSV answer now includes both programme
  exclusions and the complete INR 4,60,000 fee stated on page 10. The numeric
  SRMJEEE cutoff is not stated. Human verification is still pending.
- **Fees (SRM006–SRM009):** The listed figures and refundability statements
  match their cited pages. The tuition and hostel/transport charges are
  explicitly subject to revision where indicated in the booklet.
- **Placement (SRM010):** Treat 4,500+ as a brochure-reported figure dated by
  the brochure’s “As of February 2026” notation, not as independently verified
  placement data. Human confirmation remains pending because the source is
  image-only.

## Readiness to scale

**Not ready to scale yet.** Eight rows pass this review. SRM005 has been
revised, but human verification is pending; SRM010 still needs a human to
confirm the image-only placement figure before it is used as a gold answer.
SRM004 remains supported only as a Class X threshold, not as complete B.Tech.
eligibility guidance.

The source URLs are blank in the pilot CSV; no direct SRM PDF URL is recorded in
the source registry. The CSV was not modified during this review.
