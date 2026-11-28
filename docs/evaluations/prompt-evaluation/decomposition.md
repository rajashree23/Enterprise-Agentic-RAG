# Decomposition evaluation

Run these commands from the repository root with Python 3.12. Install the
test and evaluation dependencies:

```bash
python -m pip install -e ".[test,evaluation]"
```

The eval unit tests run without LM Studio:

```bash
python -m pytest tests/evaluations/decomposition -q
```

## 1. Capture decompositions

Start LM Studio's OpenAI-compatible server at `http://localhost:1234/v1` and
load `qwen/qwen3-8b`. Capture one decomposition per case in the versioned
dataset:

```bash
python -m tests.evaluations.decomposition.generation.capture
```

The command prints the full path to the saved file. By default, it writes to
`.artifacts/decomposition/<UTC timestamp>/outputs.json`. Use `--model` to
select a different decomposer and `--output` to set a custom path.

## 2. Grade the saved outputs

Load an independent judge in LM Studio, such as Mistral NeMo 12B Instruct.
Replace `PATH_TO_OUTPUTS_JSON` with the path printed by capture and
`JUDGE_MODEL_ID` with the model identifier exposed by LM Studio:

```bash
python -m tests.evaluations.decomposition.model.run "PATH_TO_OUTPUTS_JSON" --judge-model "JUDGE_MODEL_ID"
```

The runner writes `evaluation_report_<rubric version>.json` beside
`outputs.json`. It records deterministic checks and rubric scores, including
each judge score's reason and threshold. Use `--output` to choose a different
report path or `--base-url` to point the judge at a different LM Studio server.
Reuse the same `outputs.json` to compare judges or rubrics on identical
decompositions.

## Calibrate the judge

Run calibration when choosing a judge or changing the rubric or thresholds.
It grades a separate set of examples with human-labelled pass/fail verdicts
and measures how often the judge agrees with those verdicts. It can run before
capture or grading because it uses its own dataset.

```bash
python -m tests.evaluations.decomposition.model.calibration.run --judge-model "JUDGE_MODEL_ID"
```

The command prints the agreement rate and saves the report to
`.artifacts/decomposition/calibration/<UTC timestamp>/report_<rubric version>.json`
by default. The report shows the individual disagreements so you can see
which rubric or example the judge struggled with.

## What to commit

Commit the eval code, tests, and versioned datasets. Keep routine generated
outputs and reports under the git-ignored `.artifacts/` directory. For a
baseline worth sharing, commit a short results summary with the dataset,
prompt, and rubric versions, the decomposer and judge model IDs, and the key
scores.
