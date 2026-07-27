import gymnasium as gym

gym.register(
    id="LeIsaac-SO101-CupStack-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stack_env_cfg:CupStackEnvCfg",
    },
)
