from collections.abc import Mapping

from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams

RUBRIC_VERSION = "v2"

DEFAULT_THRESHOLDS = {
    "Requirement coverage": 0.7,
    "Atomicity": 0.7,
    "Non-redundancy": 0.7,
    "Faithfulness": 0.7,
    "Executability": 0.7,
}

EVALUATION_PARAMS = [
    SingleTurnParams.INPUT,
    SingleTurnParams.ACTUAL_OUTPUT,
    SingleTurnParams.CONTEXT,
]

REFERENCE_CONTEXT_INSTRUCTION = (
    "Treat Context as human-labelled semantic requirements, not as an expected "
    "output schema. The Actual Output is correctly represented as sub_queries. "
    "Do not penalize field names or formatting differences."
)

METRIC_STEPS = {
    "Requirement coverage": [
        REFERENCE_CONTEXT_INSTRUCTION,
        "Compare the Context requirements with the actual decomposition by meaning.",
        (
            "Check that every requested information need, entity, qualifier, and "
            "constraint is represented in the actual output."
        ),
        (
            "Accept faithful paraphrases. Lower the score only for partially "
            "represented or omitted requirements."
        ),
    ],
    "Atomicity": [
        REFERENCE_CONTEXT_INSTRUCTION,
        (
            "Check that each subquery present in the output represents one independent "
            "evidence lookup. Score omitted requirements under Requirement coverage; "
            "an omitted lookup does not lower Atomicity."
        ),
        (
            "Treat one subquery over one shared set of source records as one valid "
            "independent lookup, even when it supports several requested conclusions."
        ),
        (
            "Do not reward splitting conclusions that use the same source records "
            "into separate subqueries. Do not penalize one subquery for retaining all "
            "constraints needed for a single lookup."
        ),
    ],
    "Non-redundancy": [
        REFERENCE_CONTEXT_INSTRUCTION,
        "Compare all subqueries for repeated or substantially overlapping lookups.",
        (
            "Lower the score when multiple subqueries request the same evidence, even "
            "if they use different wording. Do not require independent lookups to be "
            "combined."
        ),
    ],
    "Faithfulness": [
        REFERENCE_CONTEXT_INSTRUCTION,
        "Compare the actual decomposition with the input and expected requirements.",
        (
            "Check that it does not omit, change, contradict, or invent entities, "
            "scope, filters, constraints, or information needs."
        ),
        (
            "Lower the score if a requested information need or constraint is missing, "
            "even when all included subqueries are accurate. Accept wording changes "
            "that preserve meaning."
        ),
    ],
    "Executability": [
        REFERENCE_CONTEXT_INSTRUCTION,
        "Check whether each subquery is independently understandable by a planner.",
        (
            "Check that each subquery retains enough entities, scope, qualifiers, and "
            "constraints to perform the evidence lookup. A subquery may contain several "
            "filters when they belong to the same lookup."
        ),
    ],
}

METRIC_NAMES = tuple(METRIC_STEPS)


def build_decomposition_metrics(
    judge: DeepEvalBaseLLM,
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
) -> list[GEval]:
    missing_thresholds = set(METRIC_STEPS) - set(thresholds)
    if missing_thresholds:
        missing = ", ".join(sorted(missing_thresholds))
        raise ValueError(f"Missing thresholds for: {missing}")

    return [
        GEval(
            name=name,
            evaluation_steps=steps,
            evaluation_params=EVALUATION_PARAMS,
            model=judge,
            threshold=thresholds[name],
            async_mode=False,
        )
        for name, steps in METRIC_STEPS.items()
    ]
