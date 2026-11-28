"""Clean-room helpers for offline GRPO grouping and White Circle event grading."""

from halo_grpo.grader_client import (
    API_VERSION,
    CHECKLIST_FLAG_CONFIDENCE,
    MAX_EVENTS_PER_REQUEST,
    GraderClient,
    GraderError,
    ScoreResult,
    weighted_term,
)
from halo_grpo.offline_grpo import (
    COMPLETIONS_PER_GROUP,
    GroupAdvantages,
    OfflineGroup,
    TrajectorySchemaError,
    group_relative_advantages,
    load_offline_jsonl,
)

__version__ = "0.1.0"

__all__ = [
    "API_VERSION",
    "CHECKLIST_FLAG_CONFIDENCE",
    "COMPLETIONS_PER_GROUP",
    "MAX_EVENTS_PER_REQUEST",
    "GraderClient",
    "GraderError",
    "GroupAdvantages",
    "OfflineGroup",
    "ScoreResult",
    "TrajectorySchemaError",
    "group_relative_advantages",
    "load_offline_jsonl",
    "weighted_term",
]
