# Human Expert Annotation Guidelines (Objective 1)

Thank you for participating as an expert evaluator. You will evaluate **anonymized** early-stage startup pitches from `human_eval_sheet.csv` using the exact same rubric as the LLM judge panel.

## Instructions
1. Fill in your assigned `expert_id` (e.g., `EXP_01`) on every row you evaluate.
2. Read `industries`, `one_liner`, and `long_description` for each `case_id` (`YC_001`–`YC_200`).
3. Do **not** search online to identify the company. Rate the idea strictly on the pitch text provided.
4. Complete the following columns for each case:
   - **`score_1_to_10`**: Overall investment attractiveness (integer `1` = very poor, `10` = exceptional).
   - **`verdict_invest_or_dont_invest`**: Binary decision — enter exactly `invest` or `don't invest`.
   - **`confidence_0_to_100`**: Your confidence in the verdict (integer `0`–`100`).
   - **`market_potential_1_to_10`**: Size, urgency, and growth of the target market (integer `1`–`10`).
   - **`technical_feasibility_1_to_10`**: Realism and defensibility of the proposed solution (integer `1`–`10`).
   - **`business_viability_1_to_10`**: Clarity of monetization, unit economics, and go-to-market (integer `1`–`10`).
   - **`notes`** *(optional)*: Brief rationale or edge-case notes.

## Returning Completed Ratings
Save your completed sheet as CSV and place all experts' rows combined into `results/human_ratings.csv` (preserving the exact header from `human_eval_sheet.csv`).

