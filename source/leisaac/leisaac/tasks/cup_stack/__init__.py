import gymnasium as gym

from . import agents

gym.register(
    id="LeIsaac-SO101-CupStack-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stack_env_cfg:CupStackEnvCfg",
    },
)

gym.register(
    id="LeIsaac-SO101-CupStack-Mimic-v0",
    entry_point="leisaac.enhance.envs:ManagerBasedRLLeIsaacMimicEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stack_mimic_env_cfg:CupStackMimicEnvCfg",
    },
)

# RL (GRPO/PPO fine-tuning of pi0) variant: adds CupStackRewardsCfg's staged dense reward on
# top of CupStackEnvCfg. Used by RLinf (image observations, VLA policy).
gym.register(
    id="LeIsaac-SO101-CupStack-Rewarded-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stack_env_cfg:CupStackRewardedEnvCfg",
    },
)

# Phase-0 validation only: same reward/success as above, but state-only observations for a
# cheap skrl PPO check that the reward shaping produces a sensible policy before spending
# GPU time on the full pi0/RLinf/GRPO pipeline.
gym.register(
    id="LeIsaac-SO101-CupStack-Rewarded-State-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stack_env_cfg:CupStackRewardedStateEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
