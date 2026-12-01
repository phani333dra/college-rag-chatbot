# Preliminary Answer-Quality Scoring Rubric

Use this rubric to assess each generated answer against the verified reference
answer and the evidence retrieved for that question. Score correctness,
faithfulness, and relevance separately on a 1-to-5 scale. These definitions
are preliminary and should be reviewed before a benchmark run.

## Correctness

Does the answer state facts that agree with the verified reference?

| Score | Description |
| --- | --- |
| 5 | All material statements are correct and the answer includes the important facts requested. |
| 4 | The answer is substantially correct, with only a minor omission or imprecision. |
| 3 | The answer is partly correct but omits or gets wrong an important detail. |
| 2 | Most of the answer is incorrect or materially misleading. |
| 1 | The answer is incorrect, contradicts the reference, or does not answer the question. |

## Faithfulness

Are the answer's claims supported by the evidence retrieved from the cited
official source?

| Score | Description |
| --- | --- |
| 5 | Every material claim is supported by the retrieved evidence; no unsupported details are added. |
| 4 | The answer is well supported, with at most a minor unsupported detail. |
| 3 | Some claims are supported, but important claims are unsupported or the evidence is incomplete. |
| 2 | Most claims lack support or the answer substantially overstates the evidence. |
| 1 | The answer is not grounded in the retrieved evidence or contradicts it. |

## Relevance

Does the answer address what the question asks?

| Score | Description |
| --- | --- |
| 5 | Direct, complete, and focused on the question. |
| 4 | Relevant and useful, with a minor omission or digression. |
| 3 | Partly addresses the question but is incomplete or includes substantial irrelevant material. |
| 2 | Only loosely related to the question. |
| 1 | Does not address the question. |

## Scoring and reporting notes

- Base scores on the actual chatbot answer, verified reference, and retrieved
  evidence for that run. Do not manually fabricate answers, scores, metrics,
  or results.
- Keep evidence-based observations with each score so another reviewer can
  understand the judgment.
- A score is not a probability or percentage. Define any aggregation rule
  before running the benchmark and report it alongside the results.
- Record uncertain cases for review instead of guessing. Update this rubric
  only through a documented version change.
