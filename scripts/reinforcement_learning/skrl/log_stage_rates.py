"""Watches a skrl CupStack training run's checkpoints directory and periodically evaluates each
new checkpoint's stage-completion rates (reach/secure_grasp/safe_lift/above_cup/insertion/
success), writing Stage/* scalars to the same TensorBoard log directory via
evaluate_cupstack_stages.py (run as a fresh subprocess per checkpoint -- isolates GPU/sim state
so a failed evaluation can never take down the watcher itself, and releases GPU memory cleanly
between cycles across what may be a multi-day training run).

Meant to run alongside train.py in the background, NOT to affect it -- failures here are logged
and skipped, never raised, so a long unattended run's stage-rate visibility degrading gracefully
is preferred over risking the watcher (or, worse, the main training run) crashing. Does not launch
Isaac Sim itself (no AppLauncher) -- it only polls a directory and shells out.
"""

import argparse
import glob
import os
import re
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument("--log_dir", type=str, required=True, help="skrl run dir, e.g. logs/skrl/cupstack_rewarded_state/<ts>_ppo_torch")
parser.add_argument("--task", type=str, default="LeIsaac-SO101-CupStack-Rewarded-State-v0")
parser.add_argument("--num_envs", type=int, default=16, help="Small on purpose -- runs concurrently with training.")
parser.add_argument("--num_episodes", type=int, default=16)
parser.add_argument("--max_steps", type=int, default=8000)
parser.add_argument("--poll_interval", type=int, default=60, help="Seconds between checkpoint-dir polls.")
parser.add_argument("--eval_timeout", type=int, default=1200, help="Per-checkpoint evaluation subprocess timeout (s).")
parser.add_argument("--isaaclab_root", type=str, default="/home/minsoo/IsaacLab")
args = parser.parse_args()

checkpoints_dir = os.path.join(args.log_dir, "checkpoints")
evaluated = set()

print(f"[watcher] watching {checkpoints_dir} every {args.poll_interval}s", flush=True)

while True:
    try:
        if os.path.isdir(checkpoints_dir):
            ckpts = glob.glob(os.path.join(checkpoints_dir, "agent_*.pt"))
            ckpts = sorted(ckpts, key=lambda p: int(re.search(r"agent_(\d+)\.pt", p).group(1)))
            for ckpt in ckpts:
                if ckpt in evaluated:
                    continue
                print(f"[watcher] evaluating {ckpt} ...", flush=True)
                cmd = [
                    os.path.join(args.isaaclab_root, "isaaclab.sh"),
                    "-p",
                    "source/leisaac/scripts/reinforcement_learning/skrl/evaluate_cupstack_stages.py",
                    "--task",
                    args.task,
                    "--checkpoint",
                    ckpt,
                    "--num_envs",
                    str(args.num_envs),
                    "--num_episodes",
                    str(args.num_episodes),
                    "--max_steps",
                    str(args.max_steps),
                    "--tb_log_dir",
                    args.log_dir,
                    "--headless",
                ]
                run_env = os.environ.copy()
                run_env.setdefault("LEISAAC_ASSETS_ROOT", os.path.join(args.isaaclab_root, "source/leisaac/assets"))
                try:
                    result = subprocess.run(
                        cmd, cwd=args.isaaclab_root, env=run_env, capture_output=True, text=True, timeout=args.eval_timeout
                    )
                    evaluated.add(ckpt)
                    if "SANITY_OK" in result.stdout:
                        print(f"[watcher] {ckpt} evaluated OK", flush=True)
                    else:
                        print(
                            f"[watcher] {ckpt} evaluation finished without SANITY_OK (may have failed).\n"
                            f"stdout tail:\n{result.stdout[-2000:]}\nstderr tail:\n{result.stderr[-2000:]}",
                            flush=True,
                        )
                except subprocess.TimeoutExpired:
                    evaluated.add(ckpt)  # don't retry a checkpoint that hangs
                    print(f"[watcher] {ckpt} evaluation TIMED OUT after {args.eval_timeout}s -- skipping", flush=True)
    except Exception as e:  # noqa: BLE001 -- watcher must never die from a single bad cycle
        print(f"[watcher] error in poll loop: {e!r}", flush=True)

    time.sleep(args.poll_interval)
