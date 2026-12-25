"""Step 1. Find gripper sensors that are not working, from the numbers alone.

A working encoder is never perfectly still: even an idle hand jitters in the last digits. So a gripper
channel that holds one single value for a whole episode is a dead sensor, not a quiet hand.

    python -m ghostgrasps.scan                                  # all 54 soft-yubi tasks
    python -m ghostgrasps.scan --repo lerobot/some_dataset      # any LeRobot v3 dataset
"""
import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import hub

COLUMNS = ["task", "ep", "gripper", "frames", "first", "low", "high", "values"]
SHORT = 15  # half a second; shorter episodes say nothing


def summarise(task, ep, state, grippers):
    """One row per episode and gripper."""
    edge = np.r_[0, np.flatnonzero(np.diff(ep)) + 1, len(ep)]
    return [
        (task, int(ep[a]), name, int(b - a), float(x[0]), float(x.min()), float(x.max()), len(np.unique(x)))
        for a, b in zip(edge[:-1], edge[1:])
        for name, x in ((name, state[a:b, k]) for name, k in grippers.items())
    ]


def gripper_columns(info):
    """Find the gripper channels by name in meta/info.json."""
    names = info["features"]["observation.state"].get("names") or []
    while isinstance(names, dict):
        names = next(iter(names.values()))
    if names and isinstance(names[0], list):
        names = names[0]
    return {str(n): k for k, n in enumerate(names) if "gripper" in str(n).lower() or "jaw" in str(n).lower()}


def scan(repo=hub.SOFT_YUBI, only=None, workers=4):
    names = hub.files(repo)
    roots = sorted(n[: -len("meta/info.json")] for n in names if n.endswith("meta/info.json"))
    if only:
        roots = [r for r in roots if r.strip("/") in only]

    def one(root):
        if repo == hub.SOFT_YUBI:
            grippers = hub.JAW
        else:
            grippers = gripper_columns(json.loads(hub.fetch(root + "meta/info.json", repo)))
        if not grippers:
            raise SystemExit(f"No channel called 'gripper' or 'jaw' in {repo}/{root}")
        rows = []
        for name in sorted(n for n in names if n.startswith(root + "data/") and n.endswith(".parquet")):
            ep, state = hub.states(io.BytesIO(hub.fetch(name, repo)))
            rows += summarise(root.strip("/"), ep, state, grippers)
        return rows

    with ThreadPoolExecutor(workers) as pool:
        table = pd.DataFrame([r for rows in pool.map(one, roots) for r in rows], columns=COLUMNS)
    table["dead"] = (table["values"] == 1) & (table.frames >= SHORT)
    return table


def blocks(table):
    """Group dead episodes that follow each other: usually one recording session."""
    dead = table[table.dead].sort_values(["task", "gripper", "ep"])
    new = (dead.ep.diff() != 1) | (dead.task != dead.task.shift()) | (dead.gripper != dead.gripper.shift())
    return dead.groupby([dead.task, dead.gripper, new.cumsum().rename("block")]).agg(
        first=("ep", "min"), last=("ep", "max"), episodes=("ep", "size"), stuck_at=("low", "median"),
        minutes=("frames", lambda n: round(n.sum() / hub.FPS / 60, 1)),
    ).reset_index().drop(columns="block")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=hub.SOFT_YUBI)
    p.add_argument("--tasks", nargs="*", help="for example mid-train/bottle_water")
    p.add_argument("--out", help="write one row per episode to this csv")
    a = p.parse_args()
    table = scan(a.repo, a.tasks)
    if a.out:
        table.to_csv(a.out, index=False, float_format="%.5g")
    count = table.groupby(["task", "ep"]).dead.any()
    print(f"{len(count)} episodes in {table.task.nunique()} task(s); {int(count.sum())} have a dead gripper sensor")
    if count.any():
        print(blocks(table).to_string(index=False))


if __name__ == "__main__":
    main()
