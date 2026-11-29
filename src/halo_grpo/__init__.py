"""Clean-room helpers for offline GRPO grouping and White Circle event grading."""

from halo_grpo.grader_client import (
    API_VERSION,
    CHECKLIST_FLAG_CONFIDENCE,
    MAX_EVENTS_PER_REQUEST,
    GraderClient,
    GraderError,
    ScoreResult,
    strip_thinking_blocks,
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
from halo_grpo.reward_composer import (
    ComposedGroupRewards,
    ComposedReward,
    RewardWeights,
    compose_group_rewards,
    compose_reward,
    compute_s_assert,
    reward_weights_from_config,
)

__version__ = "0.1.0"

__all__ = [
    "API_VERSION",
    "CHECKLIST_FLAG_CONFIDENCE",
    "COMPLETIONS_PER_GROUP",
    "MAX_EVENTS_PER_REQUEST",
    "ComposedGroupRewards",
    "ComposedReward",
    "GraderClient",
    "GraderError",
    "GroupAdvantages",
    "OfflineGroup",
    "RewardWeights",
    "ScoreResult",
    "TrajectorySchemaError",
    "compose_group_rewards",
    "compose_reward",
    "compute_s_assert",
    "group_relative_advantages",
    "load_offline_jsonl",
    "reward_weights_from_config",
    "strip_thinking_blocks",
    "weighted_term",
]
