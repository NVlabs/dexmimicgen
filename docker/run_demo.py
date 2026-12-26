"""Replay the released DexMimicGen demonstrations and count the task successes.

For every task, with the scene model and the initial state stored in each demo:
  states    load every recorded state; does the environment's own success check hold?
  actions   apply the recorded actions open loop from the recorded initial state
  mismatch  baseline: the same actions, started in the scene of another demo

Environments, success checks and the reset procedure are the authors' (`reset_to` of
scripts/playback_datasets.py). Needs the files written by docker/fetch_data.py.

Results already in $OUTPUT_DIR are kept: a second call continues an interrupted run.

Usage: python run_demo.py <data dir> [--tasks ...] [--n 10] [--jobs 2] [--key sample]
"""

import argparse
import contextlib
import csv
import glob
import json
import multiprocessing
import os
import re
import sys
import time

import h5py
import mujoco
import numpy as np
import robosuite

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")
)
import playback_datasets as upstream  # noqa: E402  (also registers the environments)

FIELDS = [
    "task",
    "mode",
    "demo",
    "scene",
    "steps",
    "success_any",
    "success_end",
    "first_success",
    "first_divergence",
    "max_divergence",
    "seconds",
    "success_uncorrected",
]
TEXT = ("task", "mode", "demo", "scene")
MODES = ("states", "actions", "mismatch")
RED_CAN = re.compile(r'name="cube_g0_vis"[^>]*rgba="0\.58 ')
MISMATCH_SHARE = 0.5
_worker = {}


def init_worker(path):
    _worker["path"] = path


def open_task():
    """Create the environment on first use: an error here must reach the parent process."""
    if "env" in _worker:
        return
    path = _worker["path"]
    meta = upstream.get_env_metadata_from_dataset(path)
    kwargs = dict(
        meta["env_kwargs"],
        env_name=meta["env_name"],
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    kwargs.pop("env_lang", None)
    with contextlib.redirect_stdout(sys.stderr):
        _worker["env"] = robosuite.make(**kwargs)
    _worker["file"] = h5py.File(path, "r")


def load_scene(name):
    group = _worker["file"]["data"][name]
    states = group["states"][()]
    upstream.reset_to(
        _worker["env"],
        {
            "states": states[0],
            "model": group.attrs["model_file"],
            "ep_meta": group.attrs.get("ep_meta", None),
        },
    )
    return states


def check(scene):
    """Success by the environment's own check, and the same without the colour correction.

    The can-sorting file names TwoArmCanSortBlue as its environment although about half of
    its demos have a red can, so the target colour is taken from the stored scene.
    """
    env = _worker["env"]
    plain = bool(env._check_success())
    if not hasattr(env, "is_red"):
        return plain, plain
    default = env.is_red
    env.is_red = bool(
        RED_CAN.search(_worker["file"]["data"][scene].attrs["model_file"])
    )
    corrected = bool(env._check_success())
    env.is_red = default
    return corrected, plain


def play(job):
    mode, demo, scene = job
    open_task()
    env = _worker["env"]
    start = time.time()
    states = load_scene(scene)
    actions = _worker["file"]["data"][demo]["actions"][()]
    success, divergence = [], []
    if mode == "states":
        for state in states:
            upstream.reset_to(env, {"states": state})
            success.append(check(scene))
        env.step(actions[-1])
        success.append(check(scene))
    else:
        for i, action in enumerate(actions):
            env.step(action)
            success.append(check(scene))
            if mode == "actions" and i + 1 < len(states):
                now = np.array(env.sim.get_state().flatten())
                divergence.append(float(np.linalg.norm(states[i + 1] - now)))
    success, uncorrected = zip(*success)
    diverged = np.flatnonzero(divergence)
    return {
        "mode": mode,
        "demo": demo,
        "scene": scene,
        "steps": len(actions),
        "success_any": int(any(success)),
        "success_end": int(success[-1]),
        "first_success": success.index(True) if any(success) else -1,
        "first_divergence": int(diverged[0]) + 1 if len(diverged) else -1,
        "max_divergence": max(divergence, default=0.0),
        "seconds": round(time.time() - start, 2),
        "success_uncorrected": int(any(uncorrected)),
    }


def run_task(path, count, jobs, key, modes, out_dir):
    task = os.path.basename(path)[: -len(".hdf5")]
    with h5py.File(path, "r") as file:
        demos = [name.decode() for name in file["mask"][key]][:count]
        source = json.loads(file.attrs["source"])
    work = [("states", d, d) for d in demos] + [("actions", d, d) for d in demos]
    crossed = max(1, round(len(demos) * MISMATCH_SHARE))
    work += [
        ("mismatch", demos[i], demos[(i + 1) % len(demos)]) for i in range(crossed)
    ]
    work = [job for job in work if job[0] in modes]
    # rows are saved as they finish, so that an interrupted run can be continued
    table = os.path.join(out_dir, task + ".csv")
    rows = []
    if os.path.exists(table):
        with open(table, newline="") as file:
            rows = [
                {k: v if k in TEXT else float(v) for k, v in row.items()}
                for row in csv.DictReader(file)
            ]
    wanted = set(work)
    rows = [row for row in rows if (row["mode"], row["demo"], row["scene"]) in wanted]
    done = {(row["mode"], row["demo"], row["scene"]) for row in rows}
    left = [job for job in work if job not in done]
    print(f"{task}: {len(done)} replays already saved, {len(left)} to do", flush=True)
    with open(table, "a", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        if file.tell() == 0:
            writer.writeheader()
        with multiprocessing.get_context("spawn").Pool(
            jobs, init_worker, (path,)
        ) as pool:
            for row in pool.imap(play, left):
                rows.append(dict(row, task=task))
                writer.writerow(rows[-1])
                file.flush()
    result = {
        "task": task,
        "demos_in_file": source["num_demos"],
        "steps_in_file": source["total"],
    }
    for mode in modes:
        part = [row for row in rows if row["mode"] == mode]
        result[mode] = [int(sum(row["success_any"] for row in part)), len(part)]
        result[mode + "_uncorrected"] = int(
            sum(row["success_uncorrected"] for row in part)
        )
        result[mode + "_end"] = int(sum(row["success_end"] for row in part))
    played = [row for row in rows if row["mode"] == "actions"] or rows
    result["bit_exact"] = sum(row["first_divergence"] < 0 for row in played)
    result["median_max_divergence"] = float(
        np.median([row["max_divergence"] for row in played])
    )
    with open(os.path.join(out_dir, task + ".json"), "w") as file:
        json.dump(result, file, indent=1)
    return result


def check_versions(out_dir):
    """Print the versions, and refuse to mix results of two MuJoCo versions in one folder."""
    versions = {"mujoco": mujoco.__version__, "robosuite": robosuite.__version__}
    print("[demo] versions:", json.dumps(versions), flush=True)
    path = os.path.join(out_dir, "versions.json")
    if os.path.exists(path):
        with open(path) as file:
            if json.load(file) != versions:
                sys.exit(f"{path} is of other versions: use another results folder")
    with open(path, "w") as file:
        json.dump(versions, file)


def ratio(pair):
    return pair[0] / pair[1]


def report(results):
    """Print the table and the four criteria, whose limits were fixed before the first run."""
    print(
        "\ntask                          demos  states   actions  bit-exact  mismatch"
    )
    for r in results:
        print(
            "{:<30}{:>5}{:>4}/{:<4}{:>4}/{:<4}{:>7}{:>8}/{:<4}".format(
                r["task"],
                r["demos_in_file"],
                *r["states"],
                *r["actions"],
                r["bit_exact"],
                *r["mismatch"],
            )
        )
    criteria = {
        "C1 at least 1000 demos in every file": [
            r["demos_in_file"] >= 1000 for r in results
        ],
        "C2 state replay succeeds in >= 95 % of the demos of every task": [
            ratio(r["states"]) >= 0.95 for r in results
        ],
        "C3 action replay succeeds in >= 50 % of the demos of every task": [
            ratio(r["actions"]) >= 0.5 for r in results
        ],
        "C4 the actions do worse in the scene of another demo": [
            ratio(r["mismatch"]) < ratio(r["actions"]) for r in results
        ],
    }
    for text, checks in criteria.items():
        verdict = "met" if all(checks) else "NOT met"
        print(f"[demo] {text}: {verdict} ({sum(checks)} of {len(checks)} tasks)")
    exact = sum(r["bit_exact"] for r in results)
    total = sum(r["actions"][1] for r in results)
    print(f"[demo] {len(results)} of 9 tasks, {total} demos replayed")
    print(f"[demo] equal to the recorded states bit by bit (no criterion): {exact}")
    passed = bool(results) and all(all(checks) for checks in criteria.values())
    print("[demo] RESULT:", "PASS" if passed else "FAIL")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--n", type=int, default=10, help="demos for each task")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--key", default="sample", choices=["sample", "calibration"])
    parser.add_argument(
        "--modes",
        nargs="+",
        default=MODES,
        choices=MODES,
        help="with fewer than all modes no PASS/FAIL is given",
    )
    parser.add_argument(
        "--report", action="store_true", help="only print the saved results"
    )
    args = parser.parse_args()
    out_dir = os.environ.get("OUTPUT_DIR", ".")
    if not args.report:
        check_versions(out_dir)
    results = []
    if args.report:
        for path in sorted(glob.glob(os.path.join(out_dir, "two_arm_*.json"))):
            with open(path) as file:
                results.append(json.load(file))
    else:
        paths = sorted(glob.glob(os.path.join(args.data_dir, "two_arm_*.hdf5")))
        for path in paths:
            if args.tasks and os.path.basename(path)[: -len(".hdf5")] not in args.tasks:
                continue
            start = time.time()
            results.append(
                run_task(path, args.n, args.jobs, args.key, args.modes, out_dir)
            )
            print(
                f"[demo] {json.dumps(results[-1])} {time.time() - start:.0f} s",
                flush=True,
            )
    if set(args.modes) != set(MODES):
        return 0
    return 0 if report(results) else 1


if __name__ == "__main__":
    sys.exit(main())
