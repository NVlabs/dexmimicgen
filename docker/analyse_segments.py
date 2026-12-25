"""Count the source segments behind the generated demos (no simulation).

DexMimicGen moves a segment of one human demo rigidly with the object it refers to.
The end-effector paths of two generated demos that use the same source segment must
therefore agree in the object's frame, up to the added action noise. For each arm, the
end-effector positions in a fixed window of steps, commanded (`target_pose`) and reached
(`eef_pose`), are expressed in the frame of every object (initial pose), and the demos
are grouped by single linkage on the mean position difference.

Usage: python analyse_segments.py <data dir> [--first 30] [--last 50]
"""

import argparse
import glob
import itertools
import os

import h5py
import numpy as np

THRESHOLDS_MM = (5, 6, 7, 8, 9, 10)


def pairwise(points):
    """Mean distance over the window between every two demos, in mm."""
    delta = points[:, None] - points[None]
    return np.sqrt((delta**2).sum(-1)).mean(-1) * 1000


def groups(distance, threshold):
    """Sizes of the connected groups of demos closer than the threshold."""
    free = set(range(len(distance)))
    sizes = []
    while free:
        stack = [free.pop()]
        size = 0
        while stack:
            current = stack.pop()
            size += 1
            near = [k for k in free if distance[current, k] < threshold]
            free.difference_update(near)
            stack.extend(near)
        sizes.append(size)
    return sorted(sizes, reverse=True)


def nearest(distance):
    masked = distance + np.diag(np.full(len(distance), np.inf))
    return float(np.median(masked.min(1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir")
    parser.add_argument("--first", type=int, default=30)
    parser.add_argument("--last", type=int, default=50)
    args = parser.parse_args()
    window = slice(args.first, args.last)
    for path in sorted(glob.glob(os.path.join(args.data_dir, "two_arm_*.hdf5"))):
        with h5py.File(path, "r") as file:
            names = [name.decode() for name in file["mask/sample"]]
            if "datagen_info" not in file["data"][names[0]]:
                print(f"{os.path.basename(path)[:-5]}: no datagen_info in this file")
                continue
            infos = [file["data"][name]["datagen_info"] for name in names]
            lengths = {len(info["target_pose"]) for info in infos}
            print(
                f"{os.path.basename(path)[:-5]}: {len(names)} demos, "
                f"{len(lengths)} distinct lengths ({min(lengths)}-{max(lengths)} steps)"
            )
            for arm, key in itertools.product(range(2), ("target_pose", "eef_pose")):
                poses = np.array([info[key][window, arm] for info in infos])
                frames = {"world": pairwise(poses[..., :3, 3])}
                for item in infos[0]["object_poses"]:
                    pose = np.array([info["object_poses"][item][0] for info in infos])
                    local = np.einsum("nij,ntjk->ntik", np.linalg.inv(pose), poses)
                    frames[item] = pairwise(local[..., :3, 3])
                best = min(frames, key=lambda name: nearest(frames[name]))
                near = ", ".join(
                    f"{name} {nearest(d):.1f}" for name, d in frames.items()
                )
                print(f"  arm {arm} {key}: nearest-neighbour distance in mm: {near}")
                counts = {t: len(groups(frames[best], t)) for t in THRESHOLDS_MM}
                print(
                    f"    frame {best}: groups by threshold (mm) {counts}; "
                    f"sizes at 8 mm {groups(frames[best], 8)[:12]}"
                )


if __name__ == "__main__":
    main()
