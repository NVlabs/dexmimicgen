"""Fetch complete demonstrations, without the camera images, from the released datasets.

The nine HDF5 files on Hugging Face take 60 GB, almost all of it images. This script
reads them over HTTP ranges and copies, for a fixed random sample of demos, only what
simulation playback needs: `states`, `actions`, `datagen_info` and the attributes (scene
XML). The output has the layout of the original files, so that the upstream script
scripts/playback_datasets.py can read it.

A file that already holds enough demos is kept.

Usage: python fetch_data.py <output dir> [--n 10] [--extra 3] [--tasks two_arm_threading ...]
"""

import argparse
import io
import json
import os
import random
import time

import h5py
import requests

REPO = "https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets/resolve/main/generated/"
TASKS = [
    "two_arm_threading",
    "two_arm_three_piece_assembly",
    "two_arm_transport",
    "two_arm_box_cleanup",
    "two_arm_drawer_cleanup",
    "two_arm_lift_tray",
    "two_arm_pouring",
    "two_arm_coffee",
    "two_arm_can_sort_random",
]


class HttpFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests with a block cache."""

    BLOCK = 1 << 16

    def __init__(self, url):
        super().__init__()
        self.session = requests.Session()
        self.origin = url
        self.url = url
        self.pos = 0
        self.cache = {}
        self.downloaded = 0
        reply = self._get(0, 0)
        # ask the Hugging Face resolver once per file, not once per range
        self.url = reply.url
        self.size = int(reply.headers["Content-Range"].split("/")[1])

    def _get(self, first, last):
        for attempt in range(8):
            try:
                reply = self.session.get(
                    self.url, headers={"Range": f"bytes={first}-{last}"}, timeout=60
                )
                if reply.status_code == 206 and len(reply.content) == last - first + 1:
                    self.downloaded += len(reply.content)
                    return reply
                message = f"HTTP {reply.status_code}"
                wait = int(reply.headers.get("Retry-After", 0)) or 2**attempt
                if reply.status_code == 403:  # the signed address has expired
                    self.url = self.origin
                elif reply.status_code == 429:  # rate limit: wait as long as asked
                    wait = max(wait, 60)
            except requests.RequestException as error:
                message, wait = type(error).__name__, 2**attempt
            print(f"  retry {attempt}: {message}, waiting {wait} s", flush=True)
            time.sleep(wait)
        raise OSError(f"cannot read bytes {first}-{last}")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.pos)
        if count <= 0:
            return 0
        first, last = self.pos // self.BLOCK, (self.pos + count - 1) // self.BLOCK
        missing = [b for b in range(first, last + 1) if b not in self.cache]
        if missing:
            low, high = missing[0], missing[-1]
            end = min((high + 1) * self.BLOCK, self.size) - 1
            content = self._get(low * self.BLOCK, end).content
            for block in range(low, high + 1):
                start = (block - low) * self.BLOCK
                self.cache[block] = content[start : start + self.BLOCK]
        data = b"".join(self.cache[b] for b in range(first, last + 1))
        start = self.pos - first * self.BLOCK
        buffer[:count] = data[start : start + count]
        self.pos += count
        return count


def fetch(task, out_dir, count, extra):
    target = os.path.join(out_dir, task + ".hdf5")
    if os.path.exists(target):
        with h5py.File(target, "r") as file:
            present = len(file["mask/sample"])
        if present >= count:
            print(f"{task}: already there, {present} demos", flush=True)
            return
    remote = HttpFile(REPO + task + ".hdf5")
    with h5py.File(remote, "r") as source, h5py.File(
        target + ".part", "w", libver="latest"
    ) as sink:
        data = source["data"]
        names = sorted(data, key=lambda name: int(name.split("_")[1]))
        # the same order for every --n: a smaller sample is a part of the larger one
        ranked = random.Random(0).sample(
            names, min(len(names), max(count, 100) + extra)
        )
        chosen = ranked[:count] + ranked[len(ranked) - extra :]
        out = sink.create_group("data")
        for key, value in data.attrs.items():
            out.attrs[key] = value
        for name in chosen:
            group = out.create_group(name)
            # the scene XML exceeds 64 kB: possible only with libver="latest"
            for key, value in data[name].attrs.items():
                group.attrs[key] = value
            for key in ("states", "actions", "datagen_info"):
                if key in data[name]:
                    source.copy(data[name][key], group, name=key)
        sink.create_dataset("mask/sample", data=[n.encode() for n in chosen[:count]])
        sink.create_dataset(
            "mask/calibration", data=[n.encode() for n in chosen[count:]]
        )
        sink.attrs["source"] = json.dumps(
            {
                "file_bytes": remote.size,
                "num_demos": len(names),
                "total": int(data.attrs["total"]),
            }
        )
    os.replace(target + ".part", target)
    print(
        f"{task}: {len(names)} demos in the file, {len(chosen)} copied, "
        f"{remote.downloaded / 1e6:.0f} MB read of {remote.size / 1e6:.0f} MB",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir")
    parser.add_argument("--n", type=int, default=10, help="demos for each task")
    parser.add_argument("--extra", type=int, default=3)
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for task in args.tasks:
        fetch(task, args.out_dir, args.n, args.extra)


if __name__ == "__main__":
    main()
