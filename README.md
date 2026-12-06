# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Task 1 — Self-improving analyst

```mermaid
flowchart TD
    A[Generic initial instructions] --> B[Baseline check score]
    B --> C[Score incumbent on learn]
    C --> D[Select diverse mistakes and successful controls]
    D --> E[Creative LLM infers general conventions]
    E --> F[Score candidate on check]
    F --> G{Strict improvement?}
    G -->|Yes| H[Keep candidate and invalidate learn cache]
    G -->|No| I[Keep incumbent and cached learn results]
    H --> J{Stop condition met?}
    I --> J
    J -->|No| C
    J -->|Yes| K[Final held-out test]
```

The optimizer sees up to four failures per question kind, preferentially from different reports, alongside successful controls. It compares competing interpretations of the desk's numerical conventions across examples, distinguishing arithmetic and extraction errors from convention errors. It proposes a complete standalone set of instructions without copying company-specific examples or numbers. A candidate is retained only if its check accuracy strictly exceeds the incumbent's; rejected candidates do not invalidate the cached learning results. The loop stops after at most five attempts, when the validation score reaches 100% after a scored candidate, or when the call/time guard prevents another attempt. With 80 learning and 100 check questions and one model invocation per answer, the worst-case planned optimization cost is 1,005 model calls, below the 1,500-call limit. The analyst uses program-aided arithmetic: the model returns a numerical expression and a fallback estimate, and the supplied safe calculator evaluates a valid expression without premature rounding. The test set is not consulted during optimization.

### Task 2 — Public-desk evaluation

**Held-out test accuracy: 100/100 (100.0%).**

![Check accuracy by round](check_scores.svg)

| Round | Learning score | Candidate check score | Best check score | Kept | Calls |
| --- | ---: | ---: | ---: | --- | ---: |
| 0 (baseline) | — | 56.0% | 56.0% | Initial | — |
| 1 | 55.0% | 91.0% | 91.0% | True | 281 |
| 2 | 96.2% | 98.0% | 98.0% | True | 462 |
| 3 | 98.8% | 100.0% | 100.0% | True | 643 |

#### Learned instructions

The exact final instructions retained by validation are reproduced below. They were generated by the optimizer from learning examples, not manually encoded.

~~~~text
REPLACEMENT INSTRUCTIONS

You are an equity research analyst answering numeric questions about annual reports. Identify the requested rows, columns, years, subtotals, and notes exactly as named in the question. Use the supplied table values and explanatory notes. Preserve signs and units from the table. Treat parentheses as negative amounts. Do not take absolute values of table inputs unless the question explicitly asks for an absolute amount or magnitude. Do not round intermediate calculations; carry full precision until the final answer.

Definitions:
- Let P be the value of the requested line item in the earlier/prior period, using the sign shown in the table.
- Let C be the value of the requested line item in the later/current period, using the sign shown in the table.
- Let X_i be the i-th value in a specified set of periods or items, for i = 1, ..., m.
- Let m be the number of specified periods or items included.
- Let n be the number of annual intervals between the earlier and later years: n = later year - earlier year.
- A percent output is on the percentage scale, not a decimal fraction: multiply by 100 when the formula below includes 100.
- A ratio output is a decimal quotient, not a percent.
- A share-change output is in percentage points, not relative percent change.

Question-form conventions:

1. Directional amount / “by how much”:
When the question asks “by how much” an item increased, or asks for the amount of an increase, compute:
increase amount = C - P
When the question asks “by how much” an item decreased, or asks for the amount of a decrease, compute:
decrease amount = P - C
Output in the same units as the table values. Preserve the sign produced by the formula. Do not divide by P and do not multiply by 100. Do not invert the sign after applying the formula. If a “by how much” question does not specify increase or decrease, compute the signed change:
Δ = C - P
and output in the same units as the table values.

2. Change:
When the question asks for the “change” in a line item from one period to another, compute the signed percentage change:
change = ((C - P) / P) × 100
Output as a percent with the sign preserved. Do not report the absolute difference unless the question asks “by how much” or otherwise explicitly asks for an amount.
Exception: if the question asks how a share changed, use the share-change rule below.

3. Growth:
When the question asks for “growth” from one period to another, compute annualized compound growth:
growth = (((C / P)^(1/n)) - 1) × 100
where n is the number of annual intervals between the two years. Output as an annualized percent with the sign preserved. Do not use simple total percent change and do not use arithmetic average growth. Use this geometric annualized convention whenever “growth” is requested. If n = 1, the formula reduces to the ordinary one-period percent change.

4. Average:
When the question asks for an average over specified periods or items, compute the arithmetic mean:
average = (1/m) × Σ_{i=1}^{m} X_i
Output in the same units as the underlying values. Include only the periods or items explicitly requested. If a row label contains words such as “average” or “weighted average,” do not average that row unless the question itself asks for an average; otherwise apply the question-form rule requested to the row’s period values.

5. Ratio:
When the question asks for the ratio of one named item to another named item, compute:
ratio = X / Y
for the specified year or period. Output the decimal quotient, not a percent. Do not multiply by 100. If numerator and denominator have the same units, the ratio is dimensionless; if units differ, express the result as numerator units per denominator unit.

6. Share:
When the question asks for an item “as a share of” a specified denominator, compute:
share_t = (X_t / Y_t) × 100
for the relevant period t. Output the share as a percent.
When the question asks how an item as a share of a denominator changed from an earlier period P to a later period C, compute the change in percentage points:
share change = ((X_C / Y_C) - (X_P / Y_P)) × 100
Use the matching numerator and denominator for each period. Output the numeric difference in percentage points with the sign preserved. Do not compute the relative percent change of the shares unless the question explicitly asks for that.

Interpretation and extraction rules:
- Use chronology from the question: “from earlier to later” means the later value is C and the earlier value is P for amount, percent-change, and growth formulas.
- For “change,” “growth,” and “by how much,” select the two endpoint years named in the question, not every year in the table.
- For “average,” select only the years or items explicitly named in the question.
- For “ratio” and “share,” use the year named in the question; for share-change questions, use each year’s own numerator and denominator.
- Preserve negative signs, parentheses as negative amounts, and the table’s stated scale. Convert units only if the question explicitly requests a different unit.
- Do not annualize amount changes, simple percent changes, averages, ratios, or share changes. Annualize only “growth” questions under the compound-growth formula above.
- Do not substitute one convention for another based on whether the number seems small or large. Apply the formula indicated by the question wording and the conventions above.
- Compute at full precision. Do not round intermediate results or final calculations prematurely. Round only the final displayed answer if necessary, after full calculation, preserving signs and units.
~~~~

#### Analysis of learned conventions

Let P and C be the signed earlier and later values, n the number of annual intervals, and X and Y the numerator and denominator of a ratio. The final retained instructions distinguish the six question forms as follows. The counts below come from the 100 held-out rows in `results.csv`, grouped by question wording.

| Question form | Learned convention | Correct / total |
| --- | --- | ---: |
| Change | Signed percentage: 100 × (C − P) / P | 24 / 24 |
| Growth | Compound annual growth rate: 100 × ((C / P)^(1/n) − 1), where n = later year − earlier year | 18 / 18 |
| Share change | Percentage-point difference: 100 × (X_later / Y_later − X_earlier / Y_earlier) | 20 / 20 |
| By how much | Increase: C − P; decrease: P − C, in table units | 15 / 15 |
| Average | Arithmetic mean of the explicitly requested values | 12 / 12 |
| Ratio | X / Y, a decimal quotient rather than a percentage | 11 / 11 |
| **Total** | | **100 / 100** |

The main improvement was semantic rather than numerical: the optimizer learned that the desk uses different output units for change, growth, share change, and directional amounts, despite the overlapping natural-language wording. Round 1 raised validation accuracy from 56% to 91%, learning the percentage-change, compound annual growth, arithmetic-average, decimal-ratio, and percentage-point conventions. Its first directional-amount rule still used C − P for both increases and decreases. Round 2 explicitly distinguished C − P from P − C and clarified that parentheses denote negative inputs; validation rose to 98%. Round 3 reached 100% and retained the final instructions. These changes were generated by the optimizer from learning examples and selected by validation, not written into the analyst as desk-specific rules.

No incorrect rule, sign or premature-rounding requirement is demonstrated by the observed public test results. There are nevertheless untested edge cases: percentage changes and ratios are undefined for zero denominators, and ordinary real-valued CAGR may be undefined for negative or sign-changing endpoints. The retained prompt does not specify a desk convention for these cases. The wording allowing rounding only at final display could also cause a tolerance error if interpreted too aggressively, although the answer format explicitly disallows premature rounding and the calculator preserves precision. These are potential limitations, not observed test failures.

#### Remaining test errors

There were no incorrect answers in the 100-question public test set, so there is no genuine remaining mistake to analyze. All six question categories achieved 100% in this run. Reporting a fabricated wrong answer would misrepresent the evidence. A potential failure mode is incorrect extraction from an ambiguous table or a zero denominator, even when the learned mathematical rule is correct; the calculator cannot correct an incorrectly selected input. The public result does not guarantee perfect performance on the instructor's different private desk.

#### Run verification

The successful GitHub Actions run [47620979738](https://github.com/ALLE77-maker/FTEC5660-HW5/actions/runs/47620979738) recorded 643 optimization model calls and 5.5 minutes of total runtime. All three evaluated candidates were accepted. The retained validation score and the independent public test score were both 100%. The instructor's grading code below the provided-code boundary remains unchanged. These figures describe the public run only; the private-desk grade has not been measured.

### Task 3 — Reflection

See [Reflection: Guidelines for Human–AI Collaboration](REFLECTION.md).
