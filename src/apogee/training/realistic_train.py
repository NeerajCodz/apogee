"""Thin entrypoint re-exporting APOGEE's realistic RL training pipeline."""

from apogee_control.realistic_train import (
    BUNDLED_RL_MODEL_RELPATH,
    REALISTIC_ENV_ID,
    SUPPORTED_ALGORITHMS,
    SUPPORTED_MODES,
    DomainRandomizationWrapper,
    RealisticPolicy,
    RealisticTrainConfig,
    RealisticTrainingCallback,
    ResidualAutopilotWrapper,
    evaluate_policy_on_env,
    find_bundled_checkpoint,
    list_realistic_checkpoints,
    load_realistic_policy,
    main,
    train_realistic,
)

__all__ = [
    "BUNDLED_RL_MODEL_RELPATH",
    "REALISTIC_ENV_ID",
    "SUPPORTED_ALGORITHMS",
    "SUPPORTED_MODES",
    "DomainRandomizationWrapper",
    "RealisticPolicy",
    "RealisticTrainConfig",
    "RealisticTrainingCallback",
    "ResidualAutopilotWrapper",
    "evaluate_policy_on_env",
    "find_bundled_checkpoint",
    "list_realistic_checkpoints",
    "load_realistic_policy",
    "main",
    "train_realistic",
]

if __name__ == "__main__":
    main()
