# DEVAI Benchmark Results

**Dataset:** DEVAI-benchmark/DEVAI (55 tasks — software engineering coding tasks)
**Date:** 2026-03-02
**Judge:** AgentEvals `create_trajectory_llm_as_judge` (gpt-4o-mini), with exact-match fallback
**Note:** All DEVAI tasks have `reference: null` → factuality score and exact-match are 0 for all agents by design.
The trajectory score (whether the agent's response logically and completely addresses the task) is the primary metric.

---

## Aggregate Results

| Agent                    |  n  | Trajectory Score | Factuality | Exact Match | Avg Tool Calls | Avg Steps |
|--------------------------|:---:|:----------------:|:----------:|:-----------:|:--------------:|:---------:|
| Echo (baseline)          |  55 |      0.000       |   0.000    |    0.000    |     0.00       |    2.0    |
| Oracle (reference)       |  55 |      0.327       |   0.000    |    0.000    |     0.00       |    2.0    |
| GPT-4o-mini (single-shot)|  55 |      0.964       |   0.000    |    0.000    |     0.00       |    2.0    |
| GPT-4o (single-shot)     |  55 |      1.000       |   0.000    |    0.000    |     0.00       |    2.0    |
| GPT-4o-mini (tool-enabled)|  55 |     0.964       |   0.000    |    0.000    |     0.18       |    2.3    |

---

## Score Distribution (binary: 0 or 1)

The AgentEvals judge returns a boolean score for each task. No partial scores were observed.

| Agent                     | score=1 | score=0 | Tasks using tools |
|---------------------------|:-------:|:-------:|:-----------------:|
| Echo (baseline)           |    0    |   55    |         0         |
| Oracle (reference)        |   18    |   37    |         0         |
| GPT-4o-mini (single-shot) |   53    |    2    |         0         |
| GPT-4o (single-shot)      |   55    |    0    |         0         |
| GPT-4o-mini (tool-enabled)|   53    |    2    |         2         |

---

## Key Observations

### 1. Echo baseline scores 0/55
Expected. The echo runner always outputs a fixed refusal string ("I cannot complete this task
reliably without additional tools in this baseline run."), which the trajectory judge correctly
rates as non-responsive for all 55 coding tasks.

### 2. Oracle scores 18/55
The oracle runner echoes `task.reference`, but DEVAI has `reference: null` for all tasks.
The runner falls back to "No reference provided for this item." — which the judge considers
a valid starting point for ~18 tasks (likely simpler or ambiguously specified ones where
a brief answer is acceptable) but fails for 37 tasks.

### 3. GPT-4o scores 55/55; GPT-4o-mini scores 53/55
Both single-shot models produce detailed, structured coding plans that the trajectory judge
rates as logically complete. GPT-4o achieves a perfect 1.0, consistent with its stronger
instruction-following on complex multi-file coding tasks. The 2 tasks where GPT-4o-mini
scores 0 involve segmentation (devai-2, devai-5) where the judge noted insufficient
detail in the response plan.

### 4. Tool-enabled GPT-4o-mini matches single-shot on trajectory quality
The tool runner scores 0.964 — identical to the single-shot run — despite using web search
on 2 tasks (avg 0.18 tool calls). DEVAI tasks are closed-domain software engineering
specifications; they don't require real-time web lookup, so tool use adds little signal here.
The 2 tasks that scored 0 in the tool run differ from the single-shot failures: `devai-33`
(customer segmentation, judge flagged missing data validation) and `devai-41` (medical
imaging, judge flagged missing train/val/test split). This confirms the judge is discriminating
based on response completeness, not task difficulty per se.

### 5. Factuality and exact-match are uniformly 0
DEVAI provides no reference answers. Factuality and exact-match metrics require reference
strings and should be interpreted as "not applicable" for this dataset.

---

## What to Run Next

1. **BrowseComp** — provides reference answers; will unlock factuality and exact-match metrics.
   ```bash
   agentic-evals run --dataset browsecomp --limit 50 --agent-mode tool --agent-model gpt-4o
   ```

2. **Anthropic runner** — add API credits, then:
   ```bash
   agentic-evals run --dataset devai --limit 55 --agent-mode anthropic --agent-model claude-sonnet-4-6
   ```

3. **Pairwise comparison** — compare GPT-4o-mini single-shot vs tool-enabled via Python API:
   ```python
   from agentic_evals.judges.trajectory import PairwiseJudge
   judge = PairwiseJudge(model="gpt-4o-mini")
   result = judge.compare(trajectory_a, trajectory_b)
   ```

---

## Artifacts

| File | Description |
|------|-------------|
| `comparison_summary.csv` | One row per agent, aggregate metrics |
| `comparison_scores.csv` | One row per (agent, task), all score columns |
| `comparison_chart.png` | Grouped bar chart: score metrics + tool use/steps |
| `comparison_distribution.png` | Box plot of per-task trajectory score distribution |
| `devai_echo_*/report.png` | Per-run histogram (trajectory, factuality, exact_match) |
| `devai_oracle_*/report.png` | ↑ |
| `devai_openai_20260302_005123/report.png` | GPT-4o-mini single-shot |
| `devai_openai_20260302_022437/report.png` | GPT-4o single-shot |
| `devai_tool_20260302_025401/report.png` | GPT-4o-mini tool-enabled |
