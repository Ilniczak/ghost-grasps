"""Step 3. Put the missing gripper signal back.

    python -m ghostgrasps.repair                       # reads the camera in every dead episode, writes the patch
    python -m ghostgrasps.repair --apply DATASET_DIR   # writes the patch into a local copy of the dataset
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import medfilt, savgol_filter

from . import hub, reader

PATCH = Path(__file__).parents[1] / "patch" / "soft-yubi-100h-gripper.parquet"


def smooth(i, reading, length):
    """One value per 30 Hz frame: fill gaps, drop single-frame spikes, remove jitter."""
    x = np.interp(np.arange(length), i, reading)
    if length >= 7:
        x = savgol_filter(medfilt(x, 5), 7, 2)
    return np.clip(x, 0, 1)


def build(scan_csv="results/scan.csv"):
    """Read every episode whose sensor is dead on the hand that does the work, and see whether that jaw moved."""
    table, model = pd.read_csv(scan_csv), reader.load()
    table["span"] = table.high - table.low
    rows, verdicts = [], []
    other = table.set_index(["task", "ep", "gripper"]).span
    for (task, hand), group in table[table.dead].groupby(["task", "gripper"]):
        opposite = "left" if hand == "right" else "right"
        # if the other jaw opened and closed normally, that hand did the job and this one was idle
        working = [e for e in group.ep if other[(task, e, opposite)] < 0.05]
        length = group.set_index("ep").frames
        for ep, i, pictures in hub.clips(task, hand, working):
            seen = reader.read(model, pictures)
            verdicts.append((task, ep, hand, reader.moved(seen), length[ep]))
            if reader.moved(seen):
                jaw = smooth(i, seen, length[ep]).astype("f4")
                rows.append(pd.DataFrame(dict(task=task, episode_index=ep, frame_index=np.arange(length[ep]), hand=hand, gripper=jaw)))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(verdicts, columns=["task", "ep", "hand", "ghost", "frames"])


def apply(dataset, patch=PATCH):
    """Rewrite the gripper in observation.state and in action (action[t] is state[t+1] in soft-yubi)."""
    patch, changed = pd.read_parquet(patch), 0
    for (task, hand), group in patch.groupby(["task", "hand"], observed=True):
        for path in sorted(Path(dataset, task, "data").rglob("*.parquet")):
            t = pq.read_table(path)
            ep, frame = t["episode_index"].to_numpy(), t["frame_index"].to_numpy()
            fix = group.set_index(["episode_index", "frame_index"]).gripper
            now = fix.reindex(pd.MultiIndex.from_arrays([ep, frame])).to_numpy()
            after = fix.reindex(pd.MultiIndex.from_arrays([ep, frame + 1])).to_numpy()
            hit = ~np.isnan(now)
            if not hit.any():
                continue
            after = np.where(np.isnan(after), now, after)  # the last frame has no next one
            for name, value in (("observation.state", now), ("action", after)):
                x = np.stack(t[name].to_numpy()).copy()
                x[hit, hub.JAW[hand]] = value[hit]
                k = t.schema.get_field_index(name)
                kind = t.schema.field(k).type
                flat = pa.array(x.reshape(-1), type=kind.value_type)
                if pa.types.is_fixed_size_list(kind):
                    column = pa.FixedSizeListArray.from_arrays(flat, kind.list_size)
                else:
                    column = pa.ListArray.from_arrays(np.arange(0, x.size + 1, x.shape[1], dtype="i4"), flat)
                t = t.set_column(k, t.schema.field(k), column)
            pq.write_table(t, path)
            changed += len(np.unique(ep[hit]))
    return changed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", metavar="DATASET_DIR")
    a = p.parse_args()
    if a.apply:
        print(f"{apply(a.apply)} episodes repaired in {a.apply}")
        return
    patch, verdicts = build()
    PATCH.parent.mkdir(exist_ok=True)
    for name in ("task", "hand"):
        patch[name] = patch[name].astype("category")
    patch.to_parquet(PATCH, index=False, compression="zstd")
    verdicts.to_csv("results/ghosts.csv", index=False)
    ghosts = verdicts[verdicts.ghost]
    print(ghosts.groupby("task").agg(ghosts=("ep", "size"), hours=("frames", lambda n: round(n.sum() / hub.FPS / 3600, 2))).to_string())
    print(f"{len(ghosts)} ghost grasps, {ghosts.frames.sum() / hub.FPS / 3600:.2f} hours; {len(verdicts) - len(ghosts)} episodes where nothing moved")


if __name__ == "__main__":
    main()
