# ADR-006: Evaluate decomposition with code and model graders

## Status

Proposed

## Context

The decomposition prompt converts a user request into the minimum set of
independent evidence-retrieval requirements. A useful evaluation must detect
both objective contract failures and semantic defects such as omitted
requirements, unnecessary splitting, duplicated work, or invented context.

Text-matching metrics cannot reliably evaluate semantic correctness because
valid decompositions may use different wording, while incorrect
decompositions may retain much of the original text. An LLM judge can evaluate
meaning but is nondeterministic and may miss objective contract violations.
Evaluation therefore combines deterministic code checks with rubric-based
model grading.

## Decision

Use a versioned dataset of human-labelled normal, edge, and adversarial cases.
Record the dataset, prompt, rubric, decomposer, and judge versions in every
evaluation report.

Evaluate every generated decomposition through two grading layers:

```text
User query -> qwen/qwen3-8b decomposition
                         |
                         +-> pytest code grader
                         +-> DeepEval rubric grader using a configurable judge
```

The `pytest` code grader performs deterministic checks for:

- valid output schema;
- nonblank sub-queries;
- labelled acceptable sub-query count or range;
- unique application-generated identifiers; and
- preservation of labelled literal entities, identifiers, and constraints.

Choose DeepEval because it works with the existing Python and `pytest` setup,
supports custom `GEval` rubrics, and allows an independent judge model. The
judge compares the generated decomposition with the original query and its
human-labelled reference requirements. It grades:

- **Requirement coverage:** preserves every requested information need and
  constraint.
- **Atomicity:** separates only requirements that need independent evidence
  lookups.
- **Non-redundancy:** does not repeat the same evidence lookup.
- **Faithfulness:** does not omit, change, or invent requirements.
- **Executability:** gives the downstream planner enough context to act.

Continue using `qwen/qwen3-8b` as the decomposer. Start with Mistral Nemo 12B
Instruct running locally as the independent rubric judge. Keep the judge
configurable so a stronger local or hosted model can replace it later without
changing the dataset, rubric, or grading logic. Calibrate any new judge against
human-reviewed examples and establish a new baseline before allowing its
results to automatically fail a release.

The judge returns structured scores with short reasons. The exact
quantization, model loading, and model unloading process belong to the
evaluation implementation rather than this ADR.

Run deterministic checks with the normal test suite. Run model-graded
evaluations separately when prompts or models change. The report compares each
judge score with its configured threshold and records the result for review.
For now, judge results are informational and cannot block a release.

## Consequences

- Structural regressions produce deterministic, explainable failures.
- Semantic grading accepts valid paraphrases while detecting quality defects
  that exact matching cannot measure.
- A separate, stronger judge is less likely to repeat the decomposer's
  mistakes, but human review is still required.
- DeepEval is an optional dependency for model grading and its tests.
- Local grading avoids hosted API costs and keeps evaluation inputs local.
- Local grading requires enough compute and memory, may be slower, and may
  produce different scores across runs.
- Versioned inputs and reports make prompt and model comparisons reproducible.

## Alternatives considered

- **Use `qwen/qwen3-8b` as its own judge.** Rejected because the same model may
  repeat or approve its own errors.
- **Use a hosted judge initially.** Deferred to avoid API costs. The
  configurable judge interface allows a hosted model to be added later after
  calibration.
- **Use Promptfoo.** Rejected for this milestone because it adds a separate
  Node-based toolchain to a Python and `pytest` project.
- **Build all grading infrastructure in-house.** Rejected because it would
  duplicate rubric execution and reporting capabilities while still requiring
  a model judge.
- **Use Ragas.** Deferred until retrieval and answer-generation evaluation are
  in scope.
- **Use LangSmith.** Deferred until hosted experiment tracking or production
  trace evaluation is required.
