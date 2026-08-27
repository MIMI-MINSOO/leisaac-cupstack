"""Verify a re-rendered HDF5 against its source.

Two things must hold at once for the augmented data to be usable:

  (a) every non-image array is preserved bit-for-bit (actions, processed_actions, states/*,
      and the non-image obs keys), and
  (b) the images actually changed.

(a) alone is not enough: a loop that injects states one frame early still reproduces
``actions`` exactly, and (b) would still pass because the pixels differ. What catches that
is comparing *all* the non-image obs keys -- ``obs/joint_pos`` and ``obs/actions`` are
phase-sensitive, so a one-frame slip shows up there immediately.

Runs on plain h5py/numpy; no Isaac Sim needed.
"""

import argparse
import sys

import h5py
import numpy as np

# Rendered outputs -- these are supposed to differ, and are checked separately by (b).
IMAGE_KEYS = ("obs/front", "obs/wrist")


def collect_leaves(group: h5py.Group, prefix: str = "") -> dict[str, h5py.Dataset]:
    """Flatten an episode group into {"obs/joint_pos": dataset, ...}."""
    leaves = {}
    for key in group:
        item = group[key]
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(item, h5py.Group):
            leaves.update(collect_leaves(item, path))
        else:
            leaves[path] = item
    return leaves


def duplicate_fraction(images: h5py.Dataset, limit: int = 60) -> float:
    """Fraction of frames byte-identical to their predecessor.

    The source data sits at ~0.5 because the cameras run at 30 Hz while the env steps at
    60 Hz. A re-render that renders on a different cadence will not match this.
    """
    n = min(limit, images.shape[0])
    if n < 2:
        return float("nan")
    block = images[:n]
    identical = sum(1 for t in range(1, n) if not np.any(block[t] != block[t - 1]))
    return identical / (n - 1)


def compare_images(orig: h5py.Dataset, new: h5py.Dataset, frame_indices) -> dict:
    """Mean-brightness shift and the fraction of pixels that visibly moved."""
    brightness_orig, brightness_new, changed = [], [], []
    for t in frame_indices:
        a = orig[t].astype(np.int16)
        b = new[t].astype(np.int16)
        brightness_orig.append(a.mean())
        brightness_new.append(b.mean())
        # >2 levels, so 8-bit rounding noise does not register as a real change
        changed.append(float(np.mean(np.abs(a - b) > 2)))
    return {
        "brightness_orig": float(np.mean(brightness_orig)),
        "brightness_new": float(np.mean(brightness_new)),
        "changed_ratio": float(np.mean(changed)),
    }


def verify_episode(orig_ep: h5py.Group, new_ep: h5py.Group, tol: float, num_image_samples: int) -> tuple[bool, list]:
    problems = []

    # --- metadata -------------------------------------------------------------------------
    orig_success = bool(orig_ep.attrs.get("success", False))
    new_success = bool(new_ep.attrs.get("success", False))
    if orig_success != new_success:
        problems.append(f"success not inherited: original={orig_success}, rerendered={new_success}")

    orig_n = int(orig_ep.attrs.get("num_samples", 0))
    new_n = int(new_ep.attrs.get("num_samples", 0))
    if orig_n != new_n:
        problems.append(f"num_samples mismatch: original={orig_n}, rerendered={new_n}")

    orig_leaves = collect_leaves(orig_ep)
    new_leaves = collect_leaves(new_ep)

    missing = sorted(set(orig_leaves) - set(new_leaves))
    if missing:
        problems.append(f"keys missing from re-rendered file: {missing}")
    extra = sorted(set(new_leaves) - set(orig_leaves))
    if extra:
        problems.append(f"unexpected extra keys: {extra}")

    # --- (a) every non-image array must be preserved ---------------------------------------
    deltas = {}
    for path in sorted(set(orig_leaves) & set(new_leaves)):
        if path in IMAGE_KEYS:
            continue
        a = np.asarray(orig_leaves[path])
        b = np.asarray(new_leaves[path])
        if a.shape != b.shape:
            problems.append(f"{path}: shape {a.shape} != {b.shape}")
            continue
        delta = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0
        deltas[path] = delta
        if delta > tol:
            problems.append(f"{path}: max|delta| = {delta:.3e} > {tol:.0e}")

    # --- (b) the images must have changed --------------------------------------------------
    image_stats = {}
    frame_count = min(orig_n, new_n)
    if frame_count > 0:
        sample_count = min(num_image_samples, frame_count)
        frame_indices = np.unique(np.linspace(0, frame_count - 1, sample_count).astype(int))
        for path in IMAGE_KEYS:
            if path not in orig_leaves or path not in new_leaves:
                continue
            if orig_leaves[path].shape != new_leaves[path].shape:
                problems.append(f"{path}: shape {orig_leaves[path].shape} != {new_leaves[path].shape}")
                continue
            stats = compare_images(orig_leaves[path], new_leaves[path], frame_indices)
            stats["dup_orig"] = duplicate_fraction(orig_leaves[path])
            stats["dup_new"] = duplicate_fraction(new_leaves[path])
            image_stats[path] = stats

    return problems, {"deltas": deltas, "images": image_stats}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a re-rendered HDF5 against its source.")
    parser.add_argument("--original", type=str, required=True, help="Source HDF5.")
    parser.add_argument("--rerendered", type=str, required=True, help="Re-rendered HDF5.")
    parser.add_argument("--tol", type=float, default=1e-6, help="Max allowed |delta| on non-image arrays.")
    parser.add_argument("--episodes", type=int, nargs="+", default=[], help="Episode indices. Empty = all.")
    parser.add_argument("--image_samples", type=int, default=20, help="Frames sampled per episode for image stats.")
    parser.add_argument(
        "--require_image_change",
        type=float,
        default=0.01,
        help=(
            "Minimum fraction of pixels that must differ for (b) to pass. Set to 0 when re-rendering with no visual"
            " randomization, where an identical output is the desired result."
        ),
    )
    args = parser.parse_args()

    orig_file = h5py.File(args.original, "r")
    new_file = h5py.File(args.rerendered, "r")
    orig_data, new_data = orig_file["data"], new_file["data"]

    def sort_key(name):
        return int(name.split("_")[1])

    orig_names = sorted(orig_data.keys(), key=sort_key)
    new_names = sorted(new_data.keys(), key=sort_key)

    print(f"original   : {args.original}  ({len(orig_names)} episodes, total={orig_data.attrs.get('total')})")
    print(f"rerendered : {args.rerendered}  ({len(new_names)} episodes, total={new_data.attrs.get('total')})")

    indices = args.episodes or list(range(min(len(orig_names), len(new_names))))
    all_problems = []

    if len(orig_names) != len(new_names) and not args.episodes:
        all_problems.append(f"episode count mismatch: {len(orig_names)} vs {len(new_names)}")

    for i in indices:
        if i >= len(orig_names) or i >= len(new_names):
            all_problems.append(f"episode index {i} out of range")
            continue
        problems, stats = verify_episode(
            orig_data[orig_names[i]], new_data[new_names[i]], args.tol, args.image_samples
        )

        print(f"\n--- {orig_names[i]} vs {new_names[i]} ---")
        deltas = stats["deltas"]
        if deltas:
            worst = max(deltas.items(), key=lambda kv: kv[1])
            print(f"  (a) {len(deltas)} non-image arrays, worst: {worst[0]} max|d| = {worst[1]:.3e}")
            for path, delta in sorted(deltas.items()):
                flag = "  " if delta <= args.tol else "XX"
                print(f"      {flag} {path:52s} {delta:.3e}")

        for path, s in stats["images"].items():
            ok = s["changed_ratio"] >= args.require_image_change
            print(
                f"  (b) {path:12s} brightness {s['brightness_orig']:6.2f} -> {s['brightness_new']:6.2f}"
                f"  changed {s['changed_ratio'] * 100:5.2f}%  {'OK' if ok else 'TOO SIMILAR'}"
            )
            print(f"      duplicate-frame fraction: original {s['dup_orig']:.3f}  rerendered {s['dup_new']:.3f}")
            if not ok:
                problems.append(
                    f"{path}: only {s['changed_ratio'] * 100:.3f}% of pixels changed -- reset events likely never"
                    " fired (check mode=\"reset\" and that the term is registered on the cfg)"
                )
            if not np.isnan(s["dup_orig"]) and abs(s["dup_orig"] - s["dup_new"]) > 0.05:
                problems.append(
                    f"{path}: duplicate-frame fraction {s['dup_new']:.3f} != source {s['dup_orig']:.3f} --"
                    " camera update cadence does not match the original"
                )

        for p in problems:
            print(f"  FAIL: {p}")
        all_problems.extend(f"{orig_names[i]}: {p}" for p in problems)

    orig_file.close()
    new_file.close()

    print("\n" + "=" * 70)
    if all_problems:
        print(f"FAILED with {len(all_problems)} problem(s):")
        for p in all_problems:
            print(f"  - {p}")
        return 1
    print("PASSED: (a) all non-image arrays preserved, (b) images changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
