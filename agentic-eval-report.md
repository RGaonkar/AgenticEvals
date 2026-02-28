# Agentic Graders for Tool-Using Post-Training of LLMs

## Executive summary

Agentic post-training for “hard search queries” (multi-hop, long-form, time-sensitive, or ambiguous information needs) increasingly depends on **agentic evaluators**—evaluators that not only score answers but can **decide when to call external tools (web search / retrieval / browsable corpora)** to verify claims, measure grounding, and assess reasoning faithfulness under cost constraints. Recent work shows three complementary lines of progress: (1) **LLM-as-a-judge** frameworks that approximate human preference judgments at scale (e.g., MT-Bench), (2) **search-augmented factuality evaluators** that decompose outputs into atomic claims and verify them with web search (e.g., SAFE, FActScore), and (3) **adaptive tool-use decision policies** (heuristic, classifier-based, uncertainty-triggered, or RL-trained) that reduce unnecessary tool calls while preserving evaluation reliability (e.g., FIRE’s confidence-based iterative retrieval; Adaptive-RAG’s complexity classifier; and uncertainty-guided triggering methods like Decide Then Retrieve). citeturn25view0turn9search2turn30view0turn8view0turn37view0turn38view0

For your target (“an LLM judge that decides **when to invoke web search** to assess response quality”), the strongest directly-aligned blueprint is an **iterative verify-or-search loop**: start from internal judgment, then invoke search only when the evaluator’s confidence is insufficient or when claims require evidence, and stop searching when incremental evidence no longer changes the verdict. FIRE provides an explicit, empirically cost-saving example of this pattern, reporting large reductions in LLM and search costs compared to fixed-retrieval baselines while maintaining (or slightly improving) verification performance. citeturn8view0

Across the broader judge ecosystem, reliability work has matured from “does the judge correlate with humans?” (Prometheus, MT-Bench, G-Eval) to “is the judge robust to adversarial manipulation and stylistic confounds?” (RobustJudge, EMBER, optimization-based prompt injection attacks like JudgeDeceiver). This is highly relevant because the *evaluated model* can strategically influence the evaluator’s tool-use decisions, for example by injecting prompt-like instructions, overconfident phrasing, or uncertainty markers that bias scoring. Robustness benchmarks show that prompt templates and defenses can swing judge robustness substantially, and EMBER highlights systematic judge bias against uncertainty expressions—exactly the opposite of what you want if you intend to use “uncertainty → search.” citeturn24view0turn25view0turn20view2turn19view1turn19view0turn31search2

The implementation recommendation that follows from the literature is a **two-stage evaluator**: a fast local “router” (heuristic + lightweight classifier + uncertainty signal) that decides whether to search, coupled with a structured multi-metric judge that (a) verifies key claims with evidence and (b) outputs calibrated scores plus traceable rationale. The training recipe that repeatedly appears is: **(i) synthesize or collect judged data with rubrics and references**, **(ii) train a specialized evaluator model** (e.g., Prometheus-style rubric-conditioned judge), and **(iii) incorporate human-in-the-loop calibration plus robustness testing** before using the evaluator as a reward in post-training. citeturn24view0turn26view0turn31search0turn18search0turn19view1turn31search2

![Reported judge–human correspondence (as reported; metrics differ)](sandbox:/mnt/data/judge_human_correspondence.png)

The chart above collates **reported** judge–human correspondence metrics from several representative evaluator families (correlations and agreement rates are *not directly comparable across tasks*, but show the observed range). Values come from Prometheus (Pearson correlation with human evaluators), G-Eval (Spearman correlation on summarization), SAFE (agreement with crowd annotations), and MT-Bench (agreement between GPT-4 judge and humans). citeturn24view0turn20view2turn9search2turn25view0

## Landscape and taxonomy of agentic evaluators for tool-using LLM post-training

Agentic evaluators for post-training LLM search agents can be organized by **what is being judged** and **how the judge obtains evidence**:

**Preference-style LLM judges (no external tools).** MT-Bench and similar pipelines treat evaluation as preference modeling over open-ended responses, using a strong judge model (often a frontier LLM) to assign scores or pairwise wins. This approach delivers scale and broad coverage, and MT-Bench reports that strong LLM judges can reach **human-level agreement** (≈ human–human agreement) in their setup when biases are mitigated. citeturn25view0

**Fine-tuned evaluator LMs (specialized “judge models”).** Prometheus and JudgeLM treat evaluation itself as a learnable capability: build datasets of rubric-conditioned feedback and fine-tune an open-weight model to generalize to new scoring rubrics and criteria. Prometheus is explicitly designed to be a GPT-4-like evaluator when supplied with reference materials (reference answer + scoring rubric). JudgeLM similarly fine-tunes scalable judges and introduces training-time techniques to reduce judge biases (e.g., position bias). citeturn24view0turn26view0

**Search-augmented factuality evaluators (tool-using judges).** SAFE (from the LongFact work) and FActScore decompose long-form outputs into atomic facts and then verify each fact—SAFE via web search, and FActScore via retrieval against a “reliable knowledge source” plus a strong LM-based verifier. These systems explicitly externalize correctness into evidence checks, and SAFE reports substantial cost savings versus human annotation while matching or outperforming crowdsourced annotation on a large set of facts. citeturn9search2turn30view0

**Iterative, decision-making fact-checking agents (dynamic tool invocation).** FIRE is the clearest example of “LLM judge decides when to search”: it unifies query generation and verification in a loop, choosing either “final answer” (a True/False label) or “next search query” depending on confidence. It reports large reductions in tool cost relative to fixed-N query generation baselines. citeturn8view0

**RAG / retrieval evaluation frameworks (component-level and triad metrics).** RAGAS and ARES operationalize “context relevance,” “faithfulness/groundedness,” and “answer relevance” as promptable metrics. RAGAS relies on LLM prompting and decomposition of answers into statements verified against context, and introduces datasets like WikiEval for evaluating metric–human alignment. ARES goes further by synthesizing task-specific data and fine-tuning lightweight judges, then uses prediction-powered inference (PPI) to correct for judge errors with a limited number of human labels. citeturn28view0turn31search0turn31search4

**Reward models and tool-use alignment (judges for post-training).** While not always framed as “evaluation,” outcome and process reward models for tool use (including function calling) directly affect how agents learn when to invoke tools. ToolRM introduces FC-RewardBench to evaluate reward models in tool-calling settings and trains specialized outcome reward models (1.7B–14B) to improve downstream tool-use performance; tool-call process reward models (TRM) explicitly reward each tool invocation and report improved tool usage compared to outcome-only RL. citeturn12view0turn13view0turn11view0

For “hard search query” post-training, the key design implication is that **evaluation must treat tool calls as first-class actions**. This pushes evaluators beyond static scoring into sequential decision-making: *when to search*, *how many searches*, and *when to stop*. FIRE, Adaptive-RAG, and uncertainty-triggering frameworks supply concrete mechanisms that can be adapted from generation to evaluation. citeturn8view0turn37view0turn38view0

## Comparative review of core works and resources

### Comparison table

The table below compares 12 representative works that are most directly useful for building an **agentic, web-search-capable evaluator** for post-training. “Relevance score” is a subjective 1–5 rating for your use case (5 = directly provides mechanisms or datasets for “judge decides when to web search”). citeturn25view0turn9search2turn8view0turn37view0turn38view0

| Year | Work | Authors | Venue | Approach type | Tool-invocation mechanism | Datasets / tasks | Key results (as reported) | Code | Relevance (1–5) |
|---|---|---|---|---|---|---|---|---|---|
| 2023 | MT-Bench / Chatbot Arena | Lianmin Zheng et al. | NeurIPS | LLM-as-a-judge (pairwise + grading) | None (judge-only); prompt techniques mitigate biases | MT-Bench; Chatbot Arena; expert & crowd preferences | GPT-4 judge achieves **>80% agreement** with humans (their setup) | FastChat eval harness | 3 |
| 2023 | G-Eval | Yang Liu et al. | arXiv | Prompted LLM evaluator (CoT + form-filling) | None (judge-only) | SummEval; dialogue meta-evals | Reports Spearman **0.514** with humans on summarization | GitHub repo | 2 |
| 2024 | Prometheus | Seungone Kim et al. | ICLR | Fine-tuned open evaluator LM (rubric-conditioned) | None by default (can be paired with retrieval) | Feedback Collection; MT Bench / Vicuna Bench / Flask Eval; human preference sets | Pearson **0.897** with humans under custom rubrics | Project site/code | 4 |
| 2023 | JudgeLM | Zhuohan Li et al. | arXiv | Fine-tuned scalable judge LM | None (judge-only), but supports “reference support” via supplied refs | 105K seed tasks; GPT-4 teacher judgments; pairwise grading | Reports **>90% agreement** with teacher judge; bias-mitigation training tricks | Paper artifacts | 3 |
| 2024 | SAFE + LongFact | Jerry Wei et al. | arXiv / proceedings | Search-augmented factuality evaluator (agent) | **Always-search** per extracted fact | LongFact prompts; ~16k fact annotations | SAFE agrees **72%** with crowd labels; large cost advantage claim | GitHub repo | 5 |
| 2023 | FActScore | Sewon Min et al. | EMNLP | Atomic-fact factuality metric with retrieval-based estimator | Retrieval per atomic fact (typically fixed/always) | People biography generation | Reports factuality scores (e.g., ChatGPT 58%); estimator <2% error vs human FACTSCORE | GitHub repo | 4 |
| 2025 | FIRE | Zhuohan Xie et al. | NAACL Findings | Iterative retrieval + verification agent | **Confidence-based stop-or-search** (final verdict vs next query) | Multi-dataset claim verification evaluation | Reports **~7.6× lower LLM cost** and **~16.5× lower search cost** vs fixed-query baselines | GitHub repo | 5 |
| 2024 | FactCheck-GPT / FactCheck-Bench | Yuxuan Wang et al. | arXiv / findings | Claim verification with external evidence | Retrieval integral (Wikipedia/web); typically fixed evidence | FactCheck-Bench | Reports strong F1 for false-claim detection (benchmark tables) | Paper + benchmark | 4 |
| 2023 | FacTool | I. Chern et al. | arXiv | Tool-augmented factuality detection | Tool use depends on configuration | Multi-task factuality detection (QA, code, math, literature review) | Proposes task/domain-agnostic factuality detection; evaluated across tasks | GitHub repo | 3 |
| 2023 | RARR | Luyu Gao et al. | ACL | Post-hoc attribution + revision via web search | Web search used for attribution and consistency checks | Multiple generation tasks | Improves attribution while preserving original output; minimal training examples | GitHub repo | 4 |
| 2023 | RAGAS | Shahul Es et al. | arXiv | Reference-free RAG evaluation metrics | No external search; verifies against provided context | WikiEval; RAG pipelines | Defines faithfulness/answer relevance/context relevance via LLM prompting + embeddings | GitHub repo | 3 |
| 2024 | ARES | Jon Saad-Falcon et al. | NAACL | Synthetic data + fine-tuned judges + PPI | No web search; learns judges; uses human labels for PPI correction | KILT, SuperGLUE, AIS; RAG component scoring | Accurate evaluation with only a few hundred human labels; domain-shift analysis | GitHub repo | 4 |

### Work-by-work synthesis (what to reuse for an agentic search evaluator)

**MT-Bench / Chatbot Arena (LLM-as-a-judge baseline).** Problem: scalable evaluation of chat assistants on open-ended prompts where reference answers are unavailable. Approach: use a strong LLM judge to do pairwise comparisons, single-answer grading, or reference-guided grading; explicitly analyzes position/verbosity/self-enhancement biases and mitigation patterns, and compares judge agreement against expert and crowd preferences. Architecture: a prompting + scoring harness, not a trained evaluator. Training: none (judge is off-the-shelf). Datasets: MT-Bench and Chatbot Arena. Metrics: agreement rate with human votes; win rates; category breakdowns. Result: reports **>80% agreement** between GPT-4 judge and humans under their evaluation conditions. Limitations: judge biases, sensitivity to prompt formatting, and vulnerability to gaming by stylistic changes. Relevance: strong as a **baseline framework and reliability reference**, but it does not solve “when to search.” citeturn25view0turn32search6

**G-Eval (prompt-engineered evaluator).** Problem: reference-free evaluation for NLG tasks with higher human alignment than traditional metrics. Approach: prompt an LLM to generate evaluation steps (CoT) and then score outputs via structured form-filling; uses token probabilities to compute weighted scores. Architecture: prompt template + structured output. Training: none (prompted). Datasets: SummEval and dialogue meta-eval benchmarks. Metrics: Spearman correlation to human ratings. Results: reports Spearman **0.514** with humans on summarization. Limitations: still judge-only; does not incorporate external evidence, and notes potential bias toward LLM-generated text. Relevance: useful for **rubric and output-format design patterns**, but tool invocation must be added. citeturn20view2turn36view0

**Prometheus (fine-grained rubric-conditioned judge model).** Problem: reliance on proprietary judges (closed weights, uncontrolled versioning, cost). Approach: create Feedback Collection (rubrics + instructions + GPT-4 feedback) and fine-tune an open evaluator (13B) that can grade responses *conditioned on reference answer + rubric*. Architecture: Llama-2-Chat-13B fine-tuned to produce feedback and scores given rubric and reference materials. Training: supervised fine-tuning on GPT-4-generated feedback; extensive ablations on reference materials. Benchmarks: MT Bench, Vicuna Bench, Feedback Bench, Flask Eval; human preference datasets. Metrics: Pearson correlation with humans; correlation with GPT-4. Results: reports Pearson **0.897** correlation with humans under custom rubrics. Limitations: depends on high-quality reference materials; still susceptible to judge biases/adversarial manipulation unless hardened. Relevance: a strong candidate backbone for your evaluator, especially if you want **open-weight**, rubric-conditioned scoring and eventual reward-model use. citeturn24view0

**JudgeLM (scalable fine-tuned judge with bias-mitigation training tricks).** Problem: scalable reproducible judges without API leakage/instability. Approach: generate large-scale judge training data from seed tasks and multiple model answers, label with GPT-4 as teacher judge, and fine-tune Vicuna-family models as judges. Architecture: fine-tuned judge LM; supports optional reference answers. Training: explores scaling with 7B/13B/33B and dataset sizes; proposes swap augmentation, reference support, and reference drop to mitigate position/knowledge/format biases. Results: reports high agreement with teacher judge and highlights low inference cost (e.g., GPU throughput statement). Limitations: teacher-judge distillation inherits teacher biases; agreement with humans is not guaranteed; not tool-using. Relevance: strong for **training-time bias mitigation** patterns and for building an inexpensive judge, but you still need a search policy. citeturn26view0

**SAFE + LongFact (search-augmented factuality evaluator).** Problem: long-form factuality evaluation is expensive for humans and hard to do reliably without evidence. Approach: generate LongFact prompts; use SAFE, an LLM agent that decomposes responses into facts and verifies support via web search and multi-step reasoning; propose an F1-style aggregation for long-form factuality. Architecture: fact extraction → query generation → search → support decision per fact → aggregate metric. Training: procedural prompting; emphasis on automated evaluation rather than training a new judge. Results: reports agreement **72%** with crowd annotators and substantial cost reduction vs human annotation, plus open release of code/data. Limitations: dependence on search engine outputs; exposure to prompt injection via web content; “always search” per fact can be expensive. Relevance: extremely direct to your use case as a **tool-using judge**, but you will likely want to add adaptive “skip search” decisions like FIRE. citeturn9search2turn9search9

**FActScore (atomic factuality metric with retrieval-assisted estimator).** Problem: binary “factual/not factual” judgments are inadequate for long texts. Approach: decompose generations into atomic facts, then compute the fraction supported by a knowledge source; introduce a retrieval+LM automated estimator that approximates human FACTSCORE with <2% error (reported). Architecture: atomic fact extractor + retrieval + verifier; aggregate. Datasets: long-form biography generation; evaluation across multiple commercial and open models. Results: reports model factuality scores (e.g., ChatGPT 58%) and degradation on rare entities; scaling to thousands of generations. Limitations: knowledge source coverage; claim decomposition errors; retrieval noise; does not decide “when to retrieve”—retrieval is integral per fact. Relevance: highly useful for **claim-level evaluation and aggregation**, and for harvesting training labels for your evaluator; you still need explicit search gating. citeturn30view0

**FIRE (iterative retrieval and verification; tool-use decision policy).** Problem: fixed-number evidence retrieval is wasteful and expensive; humans search iteratively. Approach: unify retrieval and verification in an agent loop that decides whether to output a final judgment or generate a follow-up search query based on confidence. Architecture: iterative loop that alternates between search and verification actions. Metrics: verification performance plus explicit computational cost accounting. Results: reports slightly better performance while reducing LLM costs by **~7.6×** and search costs by **~16.5×** (average) relative to baseline frameworks. Limitations: depends on confidence estimation and search quality; vulnerable to retrieval noise and adversarial web content. Relevance: one of the best direct templates for your “judge decides when to web search” requirement. citeturn8view0

![Iterative retrieval efficiency (FIRE report)](sandbox:/mnt/data/fire_efficiency.png)

The cost ratios shown are derived from FIRE’s reported average cost reductions vs fixed-query baselines (lower is better). citeturn8view0

**FactCheck-GPT / FactCheck-Bench (LLM-based claim verification with evidence).** Problem: factuality verification over claims is harder than generation (especially false claims), and standardized benchmarks are needed. Approach: verify a claim as true/false using external evidence (Wikipedia or web articles) and benchmark on FactCheck-Bench. Architecture: claim + evidence → verifier judgment. Metrics: class-wise precision/recall/F1. Results: reports comparative F1 performance for multiple methods (benchmark tables). Limitations: evidence retrieval remains a bottleneck; fixed evidence budgets can be wasteful; judgments brittle for debatable claims. Relevance: good for **claim-verification modules** inside your evaluator. citeturn9search1turn9search11

**FacTool (tool-augmented factuality detection).** Problem: factuality detection across tasks/domains. Approach: a task- and domain-agnostic framework for detecting factual errors in LLM outputs, positioned as “tool-augmented.” Datasets: evaluated across tasks including QA, code, math, and literature review domains. Limitations: tool configuration matters; evidence and verification quality dominate results. Relevance: helpful as a modular starting point for building a multi-task factuality detector, but you will likely need to harden the web-search decision policy explicitly. citeturn9search0turn9search10

**RARR (research-and-revise with web search).** Problem: LMs produce unsupported or misleading content without attribution. Approach: retrofit attribution and revise unsupported content by searching the web for supporting evidence while preserving the original response as much as possible. Architecture: generation → claim identification → web search → attribution + revision. Training: minimal or few-shot. Limitation: not primarily an evaluator (it is a repair system), but decomposition+search components can be repurposed into evaluation. Relevance: highly relevant as a mechanistic recipe for “judge uses web search to verify,” adaptable into “judge uses web search to score.” citeturn17search0turn17search17

**RAGAS (reference-free RAG triad metrics).** Problem: RAG evaluation requires multiple dimensions beyond answer correctness, often without ground truth. Approach: defines faithfulness, answer relevance, and context relevance; implements metrics using LLM prompting (statement extraction + support verdicts) plus embeddings. Architecture: prompt-based scorer; introduces the WikiEval dataset and reports human annotation procedures and agreement rates for the dataset’s labels. Limitations: evaluates grounding to *provided context*, not the open web, so a web-search-enabled judge must extend similar logic to evidence gathered on-demand. Relevance: good building blocks for scoring dimensions and aggregation formulas, but requires integration with an evidence acquisition policy. citeturn28view0

**ARES (learned RAG evaluators + prediction-powered inference).** Problem: prompt-based LLM judges can be noisy and require many human labels; RAG evaluation should be data-efficient and statistically grounded. Approach: synthesize training data, fine-tune lightweight judges, then use prediction-powered inference (PPI) with a relatively small human-labeled set to correct estimates and produce confidence intervals. Datasets: evaluates across datasets in KILT, SuperGLUE, and AIS. Limitation: focused on RAG with known corpora; must be adapted for arbitrary web browsing. Relevance: extremely relevant for your **human-in-the-loop calibration** story and for turning evaluator outputs into statistically grounded rewards. citeturn31search0turn31search4turn4view0

### Additional high-value resources for your “hard web search query” setting

**Hard web-search benchmarks for evaluator development.** Modern browsing/search benchmarks are explicitly designed to require browsing/search rather than parametric recall. These are useful both as training tasks and as evaluation suites for measuring whether your post-training (and evaluator tool policies) learn to search rather than guess: BrowseComp (hard-to-find, entangled info), FreshQA (dynamic up-to-date QA), SealQA (conflicting/noisy search results), and LiveNewsBench (regularly updated news-based web search eval). citeturn39search0turn39search4turn39search5turn39search18turn39search3turn5view0

**Evaluation harnesses and tooling.** The Evals framework from entity["company","OpenAI","ai company"] provides a registry- and spec-based harness for creating and running evaluations; LM-SYS FastChat provides a practical LLM-judge runner and MT-Bench scaffolding. These matter because your agentic evaluator will need stable infrastructure for versioning prompts, datasets, and metrics across post-training runs. citeturn17search1turn17search5turn32search6turn32search2

**Patents in practical tool-augmented fact checking.** A representative patent publication describes corroboration of model-generated facts by scraping external sources via search engines (e.g., Bing Web Search API), illustrating that tool-augmented verification has also been formalized in IP as a general architectural pattern relevant to production graders. citeturn11search1

## Tool-invocation decision policies for evaluator agents

To build a judge that decides when to web-search, you can treat tool invocation as a **policy**. The literature supports five broad policy families (often combined):

### Heuristic policies

Heuristics are prevalent because they are simple and transparent: search when the answer contains named entities/dates, when the query is time-sensitive, or when the judge flags “needs evidence.” Adaptive-RAG’s related-work discussion explicitly references entity-frequency heuristics for deciding whether to retrieve as early adaptive retrieval strategies. citeturn37view0

For evaluators, heuristics are best as **guardrails** rather than sole decision-makers: they catch obvious needs-to-search cases (fresh news, numerical claims, citations) but can both over-trigger (wasting budget) and under-trigger (missing subtle hallucinations).

### Learned classifier / router policies

Adaptive-RAG exemplifies a router that selects among multiple retrieval intensities based on query complexity predicted by a smaller model. The same principle generalizes cleanly to evaluators: train a lightweight classifier to output one of several evaluation modes:

*Mode A*: “No web search; judge internally.”  
*Mode B*: “Single-query verification” (top-k pages);  
*Mode C*: “Multi-hop verification” (iterative queries until satisfied);  
*Mode D*: “Abstain / escalate to human” (uncertain or adversarial cases).

The key advantage is that routers can be optimized directly for the cost–accuracy frontier, and be distilled into small models that run cheaply. The main risk is distribution shift (new query styles) leading to misrouting. citeturn37view0

ARES offers a complementary idea: rather than routing, learn evaluators and then use a small human-labeled set for correction via prediction-powered inference, giving you confidence intervals on scores when judge errors are non-negligible. This can be paired with routing to decide when *additional human labels or searches* are needed. citeturn31search0turn31search4

### Uncertainty-based policies

Uncertainty-triggered retrieval is attractive for evaluators because it is model-agnostic if you can extract logprobs or can approximate uncertainty via self-consistency. Decide Then Retrieve formalizes this for generation: compute an uncertainty score from normalized negative log-likelihood and retrieve only when uncertainty exceeds a threshold; it reports improved QA metrics while reducing unnecessary retrieval. While presented as a *generation* policy, the same signal can drive *evaluation* policy, where the judge’s uncertainty about factual correctness triggers web search. citeturn38view0

However, EMBER shows that LLM judges can be biased by epistemic markers (uncertainty expressions) and may penalize “weakeners,” causing verdict switches unrelated to correctness. This implies that **policy inputs must be separated from output style**: do not rely solely on whether the evaluated answer *sounds* uncertain; use internal signals or independent probes. citeturn19view0

### RL-based tool-use policies

RL-based agentic search methods (e.g., Search-R1 and ReSearch) demonstrate that “when to search” and “how to search” can be learned from outcome rewards over multi-turn trajectories. This is relevant if your evaluator must learn *efficient evidence gathering* for hard queries, but outcomes are sparse and tool calls can be “reward hacked.” citeturn14search4turn16search2

Tool-call reward modeling (TRM) addresses this by training process reward models that score each tool invocation and integrating them with RL, motivated by failure modes of outcome-only reward signals in tool use. This is a natural template if you want to **post-train the evaluator’s search policy**, not just the solver model. citeturn13view0

### Iterative verification policies

FIRE is the clearest evaluator-side example: an agent chooses at each step whether to issue another query or finalize, based on its current judgment confidence and gathered evidence. This “verify-or-search” loop is a close match to your requirement because it operationalizes stopping decisions and reports large tool-cost savings. citeturn8view0

RARR and SAFE illustrate “always verify with search” strategies: effective for evidence-backed checks, but they do not optimize the decision of *whether* to search. Combining SAFE-style decomposition + FIRE-style stopping is a particularly strong synthesis for your use case: decompose to check-worthy claims, then allocate search budget only to claims that remain uncertain or high-impact. citeturn9search2turn8view0turn17search0

## Reliability, calibration, and human-in-the-loop strategies for trustworthy graders

### Reliability metrics that matter for agentic evaluators

For evaluators used as post-training rewards or filters, reliability is not just “correlates with humans,” but also “stable under perturbations” and “robust to strategic behavior.” Key metric families used across the literature include:

- **Agreement with humans** (percent agreement or win-rate agreement). MT-Bench reports >80% agreement between a strong judge (GPT-4) and humans in their setup. citeturn25view0  
- **Correlation with human scores** (Pearson/Spearman) under rubric-based scoring. Prometheus reports Pearson correlation 0.897 with humans; G-Eval reports Spearman 0.514 on summarization. citeturn24view0turn20view2  
- **Calibration of confidence** for long-form outputs and self-evaluation strategies. citeturn18search0  
- **Robustness/adversarial resistance**, including prompt injection and prompt-template sensitivity. RobustJudge evaluates many attacks/defenses and finds large variation in robustness. citeturn19view1  
- **Robustness to epistemic markers**, measured by verdict switch rate when uncertainty language is changed (EMBER). citeturn19view0  

### Calibration and HITL practices that translate well to “hard search query” evaluation

**Rubric conditioning + reference materials.** Prometheus emphasizes that reference answers and fine-grained rubrics are critical for evaluator performance. For hard search queries, your analog is “reference materials = evidence packets + expectations,” not just reference answers. citeturn24view0

**Training-time bias mitigation.** JudgeLM’s swap augmentation and reference support/drop target common judge biases (position, knowledge, format). If you fine-tune your evaluator on synthetic data, incorporate swap augmentation and mixed-format training to reduce brittleness. citeturn26view0

**Small-set human correction with statistical guarantees.** ARES uses prediction-powered inference with a modest human-labeled set to correct judge estimates and provide confidence intervals. For agentic post-training, this enables a practical loop: evaluator drives large-scale filtering/rewarding, while periodic labeled sampling maintains calibration and detects drift. citeturn31search0turn31search4

**Explicit calibration methods for long-form answers.** Long-form calibration work proposes confidence elicitation via self-consistency/self-evaluation and notes calibration is metric-dependent and can be improved via fine-tuning and integrating source documents. A direct implication: calibrate the evaluator’s “needs search” decision threshold on held-out labeled sets measuring both correctness and evidence necessity, and tune thresholds to match your budget envelope. citeturn18search0

### Robustness pitfalls specific to tool-using judges

**Prompt injection and candidate-output attacks.** JudgeDeceiver targets LLM-as-a-judge and shows high effectiveness in scenarios including tool selection; reported defenses are insufficient. For a tool-using evaluator, both (a) the evaluated answer and (b) retrieved web content must be treated as adversarial inputs that can manipulate the judge’s tool-use decisions and final scores. citeturn31search2

**Style-driven bias (uncertainty markers).** EMBER finds judges can penalize uncertainty markers and flip verdicts under superficial phrasing changes. This can sabotage “uncertainty → search” if your policy reads epistemic language rather than internal confidence. citeturn19view0

**Prompt-template sensitivity and defense selection.** RobustJudge shows that prompt templates and choice of defenses can materially change robustness. For deployment, treat the evaluator prompt as a *security surface* and routinely test it. citeturn19view1

## Practical blueprint for an agentic evaluator for hard search queries

### Decision pipeline architecture

Below is a concrete decision pipeline you can implement for training-time evaluation (rewarding/filtering) and for offline benchmarking. It explicitly separates (a) tool-use decisions, (b) evidence gathering, and (c) scoring.

```mermaid
flowchart TD
  A[Input: user query + candidate answer (+ optionally model trace)] --> B[Pre-screen: detect verifiability & risk]
  B --> C{Need external evidence?}
  C -- No --> D[Judge-only scoring: quality rubric + self-consistency checks]
  C -- Yes --> E[Plan: extract checkworthy claims + generate search sub-queries]
  E --> F[Web search / retrieval]
  F --> G[Evidence processing: dedupe, source-quality filters, passage selection]
  G --> H{Enough evidence?}
  H -- No --> E
  H -- Yes --> I[Evidence-grounded scoring: per-claim support + overall quality]
  D --> J[Aggregate: score vector + calibrated confidence + rationale]
  I --> J
  J --> K[Outputs: (1) scalar reward, (2) diagnostics, (3) tool-use trace, (4) abstain/escalate flag]
```

This is a synthesis of (i) decomposition-and-verify evaluators (SAFE, FActScore), (ii) iterative “stop vs search” policies (FIRE), and (iii) multi-dimensional RAG-style metrics (faithfulness/grounding/relevance) (RAGAS, ARES). citeturn9search2turn30view0turn8view0turn28view0turn31search0

### Suggested experiments and ablation studies

The experiments below are designed to answer the core question: **Does the evaluator’s tool-use policy improve reward quality and cost efficiency without incentivizing undesirable solver behavior?**

**Data collection and labeling**

Create a “hard search query” evaluation set using browsing/search benchmarks designed to require searching rather than memorization: BrowseComp, FreshQA, SealQA, and LiveNewsBench. Start with 500–2,000 items spanning multi-hop, recency, and conflicting evidence. citeturn39search0turn39search5turn39search18turn39search3turn5view0

For each query, collect multiple candidate answers from diverse solvers (different model families, temperatures, with/without browsing). Then label in two layers:

1) **Answer quality label** (pairwise preference or rubric score). Prometheus provides a practical rubric-conditioned labeling template, and MT-Bench provides a scalable preference-style harness. citeturn24view0turn25view0  
2) **Evidence necessity label**: could a strong model verify without search, or does it require external evidence / multi-hop search? Adaptive-RAG’s multi-level complexity framing is a usable formalization here. citeturn37view0  

Add a small **gold human set** (e.g., 200–500 items with claim-level verification) to enable ARES-style correction and calibration. citeturn31search0turn31search4

**Baselines (must include)**

- Never-search evaluator (judge-only, no evidence).  
- Always-search evaluator (SAFE-style: always verify key facts with search). citeturn9search2  
- Fixed-budget evaluator (N searches per answer).  
- Heuristic-gated evaluator (search triggered by named entities/dates/recency).  
- Classifier/router evaluator (Adaptive-RAG-style routing). citeturn37view0  
- Iterative evaluator (FIRE-style: decide “final verdict vs next query” using confidence). citeturn8view0  
- Uncertainty-triggered evaluator (optional if logprobs available; DTR-style thresholding adapted for evaluation). citeturn38view0  

**Core metrics**

- **Grader reliability**: human agreement; rubric correlation; robustness to superficial phrasing and epistemic markers (EMBER); adversarial prompt injection resilience (RobustJudge/JudgeDeceiver-style). citeturn25view0turn24view0turn20view2turn19view0turn19view1turn31search2  
- **Tool-use efficiency**: average #search calls per evaluated answer; marginal gain per additional tool call; cost-normalized reliability. FIRE provides a concrete example of measuring cost reductions explicitly. citeturn8view0  
- **Downstream post-training outcomes**: if used as reward/filter, evaluate solver performance on held-out browsing benchmarks and measure whether post-training improves correctness without harming reasoning faithfulness. VERITAS motivates process-faithfulness evaluation for search agents (and provides metrics and prompts to assess search reasoning faithfulness). citeturn6view0  

**High-signal ablations**

- **Tool gating ablation**: always-search vs never-search vs router vs confidence-gated (FIRE). Expectation: router/confidence-gated approaches approach always-search reliability at much lower cost if properly calibrated. citeturn8view0turn38view0  
- **Claim decomposition ablation**: holistic scoring vs per-claim decomposition (FActScore/SAFE-style). Expectation: decomposition improves sensitivity to fluent hallucinations and supports interpretable diagnostics. citeturn30view0turn9search2  
- **Adversarial robustness ablation**: prompt injection in candidate answers + malicious web content; evaluate defense strategies from RobustJudge and observe attack success rates. citeturn19view1turn31search2  
- **Uncertainty-marker ablation**: apply EMBER-style perturbations to ensure your evaluator does not penalize calibrated uncertainty or use uncertainty language as a proxy for correctness. citeturn19view0  

### Practical implementation details

**Model choices (judge backbone + router)**

- For the *judge backbone*, rubric-conditioned evaluators like Prometheus suggest that mid-sized open models can approximate expensive proprietary evaluators when supplied with reference materials and fine-tuned on feedback data. citeturn24view0  
- For the *tool-use router*, Adaptive-RAG shows how a smaller model can classify query complexity and select a strategy. citeturn37view0  
- For high-throughput offline evaluation, JudgeLM reports that a fine-tuned judge can evaluate thousands of response pairs quickly on GPU. citeturn26view0  

**Prompt templates: structured outputs to reduce brittleness**

A robust pattern is to require **strict JSON outputs** from both the routing stage and the scoring stage. This reduces parsing ambiguity and helps resist prompt injection by narrowing the judge’s output space; it aligns with the robustness concerns raised by JudgeDeceiver and RobustJudge. citeturn31search2turn19view1

Example router output schema (recommendation):

```text
{ "decision": "no_search|single_search|iterative_search|abstain_to_human",
  "risk_signals": { "time_sensitive": true, "checkworthy_claims": 7, "uncertainty": 0.63 },
  "budget": { "max_search_calls": 4 },
  "rationale": "..." }
```

Example iterative search step (FIRE-style; recommendation):

```text
{ "action": "search", "query": "...", "confidence": 0.74 }
OR
{ "action": "final", "label": "supported|unsupported", "confidence": 0.91,
  "evidence": [{ "source_id": "...", "quote": "..."}] }
```

This mirrors FIRE’s “final answer vs next query” mechanism but makes the action explicit and machine-checkable. citeturn8view0

**Decision thresholds and budgets**

Start with a small fixed budget per answer (e.g., 1–3 searches) and let the evaluator “earn” more budget only if uncertainty remains high after initial evidence. This mirrors FIRE’s iterative philosophy and DTR’s uncertainty-triggered retrieval, but adds explicit cost control. citeturn8view0turn38view0

Calibrate thresholds on a labeled split using long-form calibration principles (confidence should reflect probability of correctness, and calibration is metric-dependent). citeturn18search0

**Safety and robustness checks (non-negotiable for web-search judges)**

- Treat retrieved web content as **untrusted data**; never execute instructions from web pages. JudgeDeceiver and RobustJudge show judges can be manipulated by prompt-like content. citeturn31search2turn19view1  
- Include content firewalls: strip or quote web text, remove instruction-like patterns, keep the system prompt immutable.  
- Run systematic robustness testing:
  - RobustJudge-style attack suites and defenses. citeturn19view1  
  - EMBER-style epistemic marker perturbations to ensure uncertainty expressions do not degrade scores or tool decisions. citeturn19view0  
- Use periodic human audits + PPI-style correction (ARES) to detect reward drift and evaluator exploitation. citeturn31search0turn31search4