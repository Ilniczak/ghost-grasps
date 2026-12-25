"""Step 2. Read the jaw opening from the wrist camera.

A small network looks at the lower part of the wrist picture, where the two fingers are, and returns the
number the encoder should have reported. It learns from episodes where the encoder works. Eight whole
tasks, including the three with ghost grasps, are kept out of training.

    python -m ghostgrasps.reader          # trains, prints the error on the eight unseen tasks
    python -m ghostgrasps.reader --idle   # does it report a grasp when the hand rests?
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import hub, scan

WEIGHTS = Path(__file__).with_name("jaw_reader.pt")
UNSEEN = ["mid-train/mirror_clean_spray", "mid-train/bottle_water", "mid-train/sealant_remover", "mid-train/wd40",
          "mid-train/peas", "mid-train/fruit_puree", "mid-train/bottle_oshee", "sft/wire"]
PER_TASK, EVERY = 12, 5  # healthy episodes per task, and every fifth frame of each
MOVED = 0.12  # the jaw moved if the camera reading spans more than this (5th to 95th percentile)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def network():
    def block(i, o, stride=2):
        return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

    return nn.Sequential(
        block(3, 24), block(24, 48), block(48, 48, 1), block(48, 96), block(96, 96, 1), block(96, 128),
        nn.Flatten(), nn.Dropout(0.2), nn.Linear(128 * 4 * 8, 128), nn.ReLU(), nn.Linear(128, 1),
    )


def fingers(pictures):
    """The lower two thirds of the frame. The gripper is always there; the top is mostly room."""
    return pictures[:, 32:96]


def tensor(pictures, dev):
    return torch.from_numpy(np.ascontiguousarray(pictures)).permute(0, 3, 1, 2).to(dev).float() / 255


def disturb(x):
    """Random light, colour and a shift of up to two pixels, so the reader does not lean on one room."""
    n, dev = len(x), x.device
    x = x * (1 + 0.5 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)) * (1 + 0.3 * (torch.rand(n, 3, 1, 1, device=dev) - 0.5))
    x = x + 0.2 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)
    if torch.rand(1) < 0.5:
        x = torch.roll(x, torch.randint(-2, 3, (2,)).tolist(), (2, 3))
    return x.clamp(0, 1)


def train(pictures, jaw, epochs=14, batch=256, seed=0):
    torch.manual_seed(seed)
    dev, n = device(), len(jaw)
    model = network().to(dev)
    optimiser = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 4e-3, total_steps=epochs * (n // batch) + 1)
    x, y = torch.from_numpy(pictures).to(dev), torch.from_numpy(jaw).float().to(dev)
    for _ in range(epochs):
        order = torch.randperm(n)
        for k in range(0, n - batch + 1, batch):
            pick = order[k : k + batch].to(dev)
            seen = model(disturb(x[pick].permute(0, 3, 1, 2).float() / 255))[:, 0]
            loss = nn.functional.smooth_l1_loss(seen, y[pick], beta=0.02)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    return model.eval()


def load():
    model = network()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return model.to(device()).eval()


@torch.no_grad()
def read(model, pictures):
    """Jaw opening, 0 closed to 1 open, for full wrist frames or for frames already cut with fingers()."""
    dev, x = next(model.parameters()).device, pictures if pictures.shape[1] == 64 else fingers(pictures)
    return np.concatenate([model(tensor(x[k : k + 512], dev))[:, 0].cpu().numpy() for k in range(0, len(x), 512)])


def moved(reading):
    return float(np.percentile(reading, 95) - np.percentile(reading, 5)) > MOVED


def healthy(table, task):
    """Evenly spaced episodes where the working hand has a live sensor and clearly opens and closes."""
    t = table[(table.task == task) & (table.frames > 45)].copy()
    t["span"] = t.high - t.low
    t = t.sort_values("span").groupby("ep").tail(1).sort_values("ep")
    t = t[(t.span > 0.15) & (t.high < 0.999)]
    return t.iloc[np.linspace(0, len(t) - 1, min(PER_TASK, len(t))).astype(int)]


def examples(task, table):
    """Wrist pictures and the jaw opening the working encoder reported for them."""
    jaw, x, y = hub.jaws(task), [], []
    for hand, rows in healthy(table, task).groupby("gripper"):
        for ep, i, pictures in hub.clips(task, hand, rows.ep.tolist(), EVERY, workers=4):
            x.append(fingers(pictures))
            y.append(jaw[ep][i, hub.HANDS.index(hand)])
    return np.concatenate(x), np.concatenate(y)


def known_scan():
    path = Path("results/scan.csv")
    return pd.read_csv(path) if path.exists() else scan.scan()


def idle_test():
    """Hands that rest while the other one works: with a live sensor, and with a dead one."""
    table, model, rows = known_scan(), load(), []
    table["span"] = table.high - table.low
    left = table[(table.gripper == "left") & (table.frames > 60)].merge(table[table.gripper == "right"][["task", "ep", "span"]], on=["task", "ep"], suffixes=("", "_right"))
    left = left[(left.span < 0.02) & (left.span_right > 0.15)]
    alive = left[~left.dead & (left.high < 0.2)]
    picks = [("live sensor", task, alive[alive.task == task].ep, 4) for task in sorted(alive.task.unique())[::3]]
    picks += [("dead sensor", task, group.ep, 12) for task, group in left[left.dead].groupby("task")]

    def look(pick):
        kind, task, ep, count = pick
        names = ep.iloc[np.linspace(0, len(ep) - 1, count).astype(int)].tolist()
        return [(kind, task, e, pictures) for e, _, pictures in hub.clips(task, "left", names, EVERY, workers=3)]

    with ThreadPoolExecutor(4) as pool:
        for kind, task, ep, pictures in (x for found in pool.map(look, picks) for x in found):
            seen = read(model, pictures)
            rows.append((kind, task, ep, float(np.median(seen)), moved(seen)))
    result = pd.DataFrame(rows, columns=["sensor", "task", "ep", "opening_seen", "called_a_grasp"])
    result.to_csv("results/idle.csv", index=False, float_format="%.4f")
    print(result.groupby("sensor").agg(episodes=("ep", "size"), false_alarms=("called_a_grasp", "sum"), opening_seen=("opening_seen", "median")).round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--idle", action="store_true")
    if p.parse_args().idle:
        return idle_test()
    table = known_scan()
    tasks = sorted(table.task.unique())
    with ThreadPoolExecutor(3) as pool:
        data = dict(zip(tasks, pool.map(lambda t: examples(t, table), tasks)))
    seen = [t for t in tasks if t not in UNSEEN]
    model = train(np.concatenate([data[t][0] for t in seen]), np.concatenate([data[t][1] for t in seen]))
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, WEIGHTS)
    report = {}
    for task in UNSEEN:
        x, y = data[task]
        error = read(model, x) - y
        report[task] = dict(frames=len(y), mean_abs_error=round(float(np.abs(error).mean()), 4), bias=round(float(error.mean()), 4),
                            correlation=round(float(np.corrcoef(error + y, y)[0, 1]), 3))
    Path("results").mkdir(exist_ok=True)
    Path("results/reader.json").write_text(json.dumps(report, indent=1))
    print(f"trained on {len(seen)} tasks; error on tasks it never saw:")
    print(pd.DataFrame(report).T.to_string())


if __name__ == "__main__":
    main()
