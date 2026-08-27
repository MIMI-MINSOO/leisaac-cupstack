"""Re-render recorded LeIsaac demonstrations under new visual conditions.

This is *not* ``replay.py``. ``replay.py --replay_mode=state`` feeds the recorded joint
positions back in as position *targets* and lets PhysX re-simulate, so contacts (the
gripper closing on the marker) can diverge from the source trajectory. Here physics never
advances: every frame the scene is force-written to the recorded state via
``scene.reset_to()``, re-rendered, and the fresh pixels are recorded next to the
*original* action labels. Actions, processed actions and states come straight out of the
source file, so they are bit-identical by construction; only the images change.

The visual conditions themselves come from ``mode="reset"`` event terms on the env cfg,
which fire once per episode inside ``env.reset_to()``. See ``--randomize_seed``.
"""

"""Launch Isaac Sim Simulator first."""
import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)
import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Re-render recorded leisaac demonstrations with new visual conditions.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--dataset_file", type=str, default="./datasets/dataset.hdf5", help="Source HDF5 to re-render (read-only)."
)
parser.add_argument(
    "--output_file", type=str, default=None, help="Destination HDF5 for the re-rendered demos. Must not exist."
)
parser.add_argument(
    "--randomize_seed",
    type=int,
    default=0,
    help=(
        "Condition id. Offsets the per-episode reset seed so each condition draws different lighting/colors while"
        " staying reproducible across runs. 0 reproduces nothing in particular -- it is just condition #0."
    ),
)
parser.add_argument(
    "--select_episodes",
    type=int,
    nargs="+",
    default=[],
    help="A list of episode indices to re-render. Keep empty to re-render all episodes.",
)
parser.add_argument(
    "--task_type",
    type=str,
    default=None,
    help=(
        "Teleop device the source dataset was recorded with. Must match the original recording, otherwise the action"
        " term (and therefore the action dimension) will not line up. Defaults to 'so101leader' for single-arm tasks."
    ),
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments. Only 1 is supported.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

app_launcher_args = vars(args_cli)
# rendering is the entire point of this script, so cameras are never optional
app_launcher_args["enable_cameras"] = True

# launch omniverse app
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app

import contextlib
import os

import gymnasium as gym
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import DatasetExportMode
from isaaclab.utils.datasets import HDF5DatasetFileHandler
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.enhance.managers import StreamingRecorderManager
from leisaac.utils.env_utils import get_task_type

import leisaac  # noqa: F401

# Condition seeds are laid out as `source_seed + CONDITION_STRIDE * condition_id + episode_index`.
# The stride has to exceed any realistic episode count so two conditions can never collide;
# the `+ episode_index` term is what makes lighting differ *between* episodes.
#
# It is needed because the recorded seed is NOT per-episode: teleop_se3_agent.py sets
# `env_cfg.seed = int(time.time())` once at launch and the recorder copies that same value onto
# every episode. Every episode in a given source file therefore carries an identical seed, and
# offsetting by condition alone would give all of them identical lighting.
CONDITION_STRIDE = 1_000_000


def slice_state(state, index: int):
    """Take frame ``index`` out of a recorded ``states`` dict, keeping the leading env axis.

    ``EpisodeData.data["states"]`` mirrors the layout of ``InteractiveScene.get_state()``
    but with a leading time axis::

        {"articulation": {"robot": {"joint_position": (T, 6), ...}},
         "rigid_object": {"marker": {"root_pose": (T, 7), ...}, ...}}

    ``scene.reset_to()`` expects each leaf shaped ``(len(env_ids), ...)``, so a single-frame
    slice ``[t:t+1]`` (rather than ``[t]``) is exactly the right shape for num_envs == 1.
    """
    if isinstance(state, dict):
        return {key: slice_state(value, index) for key, value in state.items()}
    return state[index : index + 1]


def to_device(data, device):
    """Recursively move a nested dict of tensors onto ``device``."""
    if isinstance(data, dict):
        return {key: to_device(value, device) for key, value in data.items()}
    return data.to(device)


def render_and_update(env: ManagerBasedRLEnv) -> None:
    """Refresh the RTX sensors without advancing physics.

    ``sim.render()`` draws the current stage into the annotators; ``scene.update(dt)`` then
    ticks the sensors so they pull those annotators into their data buffers. The dt matters:
    the cameras carry ``update_period = 1/30`` while ``physics_dt`` is 1/60, so they only
    refresh on every other call. That is what produces the duplicated-every-other-frame
    pattern present in the source dataset, and passing ``physics_dt`` here reproduces it.
    """
    env.sim.render()
    env.scene.update(dt=env.physics_dt)


def main():  # noqa: C901
    if args_cli.output_file is None:
        raise ValueError("--output_file is required.")
    if not os.path.exists(args_cli.dataset_file):
        raise FileNotFoundError(f"The dataset file {args_cli.dataset_file} does not exist.")
    if os.path.abspath(args_cli.dataset_file) == os.path.abspath(args_cli.output_file):
        raise ValueError("--output_file must differ from --dataset_file; the source dataset is read-only.")
    if os.path.exists(args_cli.output_file):
        raise FileExistsError(f"{args_cli.output_file} already exists. Refusing to overwrite re-rendered data.")
    if args_cli.num_envs != 1:
        # The loop force-writes one recorded trajectory per frame; more than one env would need
        # per-env episode bookkeeping and buys nothing, since rendering is the bottleneck anyway.
        raise ValueError("Only --num_envs=1 is supported.")

    output_dir = os.path.dirname(os.path.abspath(args_cli.output_file))
    output_file_name = os.path.splitext(os.path.basename(args_cli.output_file))[0]
    os.makedirs(output_dir, exist_ok=True)

    # --- source dataset -------------------------------------------------------------------
    source_handler = HDF5DatasetFileHandler()
    source_handler.open(args_cli.dataset_file)
    episode_count = source_handler.get_num_episodes()
    if episode_count == 0:
        raise ValueError("No episodes found in the source dataset.")
    episode_names = list(source_handler.get_episode_names())

    episode_indices = args_cli.select_episodes or list(range(episode_count))
    episode_indices = [i for i in episode_indices if i < episode_count]

    # --- environment ----------------------------------------------------------------------
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    task_type = get_task_type(args_cli.task, args_cli.task_type)
    env_cfg.use_teleop_device(task_type)

    # No physics is stepped, so nothing can ever terminate. Clearing the terminations also keeps
    # the recorder from inventing a success verdict of its own (see the success handling below).
    env_cfg.terminations = {}

    # Recorder wiring, mirroring teleop_se3_agent.py's setup.
    env_cfg.recorders.dataset_export_dir_path = output_dir
    env_cfg.recorders.dataset_filename = output_file_name
    # EXPORT_ALL (not EXPORT_SUCCEEDED_ONLY): the streaming recorder can then flush every
    # `flush_steps` frames instead of holding a whole ~320 MB episode in memory. Success is
    # inherited from the source file and written on every flush, so the final write carries the
    # correct flag either way -- and if inheritance ever broke, episodes would still land on disk
    # to be caught by verification rather than silently vanishing.
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL
    # `record_pre_reset` unconditionally re-derives success from the termination manager (which we
    # just emptied -> always False) before exporting. Exporting there would therefore overwrite the
    # inherited flag with False and isaaclab2lerobot.py would drop every episode. Export explicitly
    # at the end of each episode instead, right after setting the inherited success.
    env_cfg.recorders.export_in_record_pre_reset = False
    env_cfg.recorders.export_in_close = False

    env: ManagerBasedRLEnv = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    del env.recorder_manager
    env.recorder_manager = StreamingRecorderManager(env_cfg.recorders, env)
    env.recorder_manager.flush_steps = 100
    env.recorder_manager.compression = "lzf"

    if hasattr(env, "initialize"):
        env.initialize()
    env.reset()
    # That startup reset already fired `record_post_reset`, leaving an `initial_state` entry in the
    # episode buffer. `EpisodeData.add()` *appends to a list* which `pre_export()` later stacks, so
    # the first episode's `reset_to` would add a second entry and export initial_state with shape
    # (2, 1, N) instead of (1, N). Hand the recorder a fresh EpisodeData before the loop starts.
    env.recorder_manager.reset()

    env_ids = torch.tensor([0], device=env.device)
    rerendered = 0

    with contextlib.suppress(KeyboardInterrupt), torch.inference_mode():
        for episode_index in episode_indices:
            # Load onto the CPU: the episode carries its original obs/front and obs/wrist arrays
            # (~0.9 MB/frame), which we do not need on the GPU -- only actions and states move over.
            episode = source_handler.load_episode(episode_names[episode_index], "cpu")
            if episode is None or "actions" not in episode.data:
                print(f"[skip] {episode_names[episode_index]}: no actions recorded")
                continue

            actions = episode.data["actions"].to(env.device)
            states = to_device(episode.data["states"], env.device)
            initial_state = to_device(episode.get_initial_state(), env.device)
            num_frames = actions.shape[0]

            source_seed = int(episode.seed) if episode.seed is not None else 0
            seed = source_seed + CONDITION_STRIDE * args_cli.randomize_seed + episode_index
            # The streaming recorder stamps `env.cfg.seed` onto the exported episode, so setting it
            # here is what makes the output file record the seed that actually produced its pixels.
            env.cfg.seed = seed

            # One reset per episode. This is the only call that runs `_reset_idx`, and therefore the
            # only point at which the mode="reset" visual randomization events fire -- keeping the
            # lighting constant for the whole episode instead of flickering frame to frame. The
            # recorded state is written *after* those events, which is why object-pose randomization
            # is a no-op here while lighting/material randomization survives.
            env.reset_to(initial_state, env_ids, seed=seed, is_relative=True)

            print(
                f"[{rerendered + 1}/{len(episode_indices)}] {episode_names[episode_index]}: "
                f"{num_frames} frames, seed={seed}, success={bool(episode.success)}"
            )

            for t in range(num_frames):
                # Invariant at the top of this iteration: the scene holds initial_state (t == 0) or
                # states[t-1] (t > 0). That is deliberate. In a real env.step() the recorder's
                # `obs` is whatever obs_buf held *before* the step, i.e. the observation computed at
                # the end of the previous step. Verified against the source data:
                #   obs/joint_pos[1:] == states[:-1]   (max|d| = 0.0)
                #   obs/joint_pos[0]  == initial_state (max|d| = 0.0)
                #   obs/actions[1:]   == actions[:-1]  (max|d| = 0.0)
                # Injecting states[t] before computing obs[t] would shift every observation one
                # frame ahead of the source -- images included.
                render_and_update(env)
                env.obs_buf = env.observation_manager.compute()

                # Sets action_manager.action (recorded as `actions`, and read back by the
                # mdp.last_action observation term) and computes processed_actions. `apply_action`
                # is deliberately never called: the scene is force-written below regardless, so
                # letting the controller drive the robot would only reintroduce physics.
                env.action_manager.process_action(actions[t : t + 1])
                env.recorder_manager.record_pre_step()  # -> actions[t], obs[t]

                # Advance the scene to the end-of-step-t state without touching PhysX.
                env.scene.reset_to(slice_state(states, t), env_ids, is_relative=True)
                env.sim.forward()  # flush the writes into the asset data buffers
                env.recorder_manager.record_post_step()  # -> states[t], processed_actions[t]

            # Inherit the source verdict verbatim; re-rendering never re-judges success.
            env.recorder_manager.set_success_to_episodes(
                env_ids, torch.tensor([bool(episode.success)], device=env.device)
            )
            env.recorder_manager.export_episodes(env_ids)
            rerendered += 1

            del episode, actions, states, initial_state

    source_handler.close()
    if hasattr(env.recorder_manager, "finalize"):
        env.recorder_manager.finalize()
    env.close()
    print(f"Finished re-rendering {rerendered} episode(s) into {args_cli.output_file}")


if __name__ == "__main__":
    main()
    simulation_app.close()
