"""Step 5. What does a robot learn from these labels?

The same small network learns to close the gripper from the wrist camera three times: on the data as
published, with the ghost grasps dropped, and with them repaired. The share of ghost grasps in training
is the share in the published task (18%). It is tested on 71 later episodes from a separate block.

In the test the pictures and the arm motion come from the recording; the gripper is the network's own,
frame after frame, and it drives the simulated fingers. This is a small stand-in for a large policy.

    python -m ghostgrasps.policy
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from . import hub
from .reader import device
from .replay import HAND, TASK, grasp_and_release, restored, run

AHEAD, EVERY = 15, 3  # predict the jaw half a second ahead, ten times per second
TRAIN, TEST = range(181, 700), range(420, 491)
SEEDS, STEPS, BATCH = 3, 1200, 256


class Policy(nn.Module):
    """Wrist picture, and optionally the current jaw opening, to the jaw opening half a second later."""

    def __init__(self, feels_jaw):
        super().__init__()

        def block(i, o, stride=2):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

        self.feels_jaw = feels_jaw
        self.eye = nn.Sequential(block(3, 24), block(24, 48), block(48, 96), block(96, 96, 1), nn.Flatten(),
                                 nn.Dropout(0.1), nn.Linear(96 * 4 * 8, 128), nn.ReLU())
        self.touch = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(160, 128), nn.ReLU(), nn.Linear(128, 1))

    def act(self, seen, jaw):
        return self.head(torch.cat([seen, self.touch(jaw[:, None] * self.feels_jaw)], 1))[:, 0]

    def forward(self, pictures, jaw):
        return self.act(self.eye(pictures), jaw)


def small(pictures):
    return np.stack([np.asarray(Image.fromarray(p).resize((64, 48)))[16:] for p in pictures])


def samples(names, frames, jaw):
    x, now, later = [], [], []
    for e in names:
        i, pictures = frames[e]
        ok = i + AHEAD < len(jaw[e])
        x.append(pictures[ok])
        now.append(jaw[e][i[ok]])
        later.append(jaw[e][i[ok] + AHEAD])
    return [torch.from_numpy(np.concatenate(a)).to(device()) for a in (x, now, later)]


def fit(data, feels_jaw, seed):
    torch.manual_seed(seed)
    x, now, later = data
    model = Policy(feels_jaw).to(device())
    optimiser = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, total_steps=STEPS + 1)
    for _ in range(STEPS):
        k = torch.randint(len(now), (BATCH,), device=x.device)
        light = 1 + 0.4 * (torch.rand(BATCH, 1, 1, 1, device=x.device) - 0.5)
        pictures = (x[k].permute(0, 3, 1, 2).float() / 255 * light).clamp(0, 1)
        loss = nn.functional.mse_loss(model(pictures, now[k]), later[k])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    return model.eval()


@torch.no_grad()
def drive(model, frames, names, length, start):
    """Let the policy move its own gripper through each recording. Returns the jaw at 30 Hz."""
    dev = next(model.parameters()).device
    eye = []
    for e in names:
        x = torch.from_numpy(frames[e][1]).to(dev).permute(0, 3, 1, 2).float() / 255
        eye.append(model.eye(x).cpu())
    model = model.cpu()
    out = []
    for e, seen in zip(names, eye):
        jaw, path = torch.tensor([start[e]], dtype=torch.float32), []
        for k in range(len(seen)):
            jaw = jaw + (model.act(seen[k : k + 1], jaw) - jaw) * (EVERY / AHEAD)
            path.append(jaw.item())
        out.append(np.interp(np.arange(length[e]), frames[e][0], path))
    return out


def main():
    column, pose = hub.JAW[HAND], hub.HAND_POSE[HAND]
    state = hub.table(TASK)
    jaw = {e: s[:, column] for e, s in state.items()}
    healthy = [e for e in TRAIN if np.ptp(jaw[e]) > 0.12 and jaw[e].max() < 0.999 and len(jaw[e]) > 90]
    test, train = [e for e in healthy if e in TEST], [e for e in healthy if e not in TEST]
    fixed = {e: j.astype("f4") for e, j in restored().items()}
    share = len(fixed) / len(state)
    rng = np.random.default_rng(0)
    some = sorted(rng.choice(list(fixed), round(len(train) * share / (1 - share)), replace=False).tolist())
    few = sorted(rng.choice(train, 40, replace=False).tolist())
    frames = {e: (i, small(p)) for e, i, p in hub.clips(TASK, HAND, healthy + list(fixed), EVERY)}
    print(f"{len(train)} healthy and {len(some)} ghost episodes to learn from, {len(test)} to test on", flush=True)

    jobs, labels = [], []
    for setting, good, ghosts, inputs in (("full", train, some, (True, False)), ("few healthy", few, list(fixed), (True,))):
        versions = {"as published": (good + ghosts, jaw), "dropped": (good, jaw), "repaired": (good + ghosts, {**jaw, **fixed})}
        data = {name: samples(names, frames, target) for name, (names, target) in versions.items()}
        for feels_jaw in inputs:
            for name in versions:
                for seed in range(SEEDS):
                    model = fit(data[name], feels_jaw, seed)
                    for begin in ("at rest", "open"):
                        start = {e: jaw[e][0] if begin == "at rest" else 1.0 for e in test}
                        for e, path in zip(test, drive(model.to(device()), frames, test, {e: len(jaw[e]) for e in test}, start)):
                            grasp, release = grasp_and_release(jaw[e])
                            gap = np.median(path[grasp + 5 : release - 5]) - np.median(jaw[e][grasp + 5 : release - 5])
                            labels.append((setting, "camera and jaw" if feels_jaw else "camera only", name, seed, begin, e, gap))
                            jobs.append((len(jobs), state[e][:, pose], path, jaw[e]))
                print(setting, feels_jaw, name, "trained", flush=True)
    with ProcessPoolExecutor() as pool:
        result = list(pool.map(run, jobs, chunksize=16))
    table = pd.DataFrame(labels, columns=["setting", "input", "data", "seed", "start", "ep", "gap"])
    table["held"], table["delivered"] = [r[1] for r in result], [r[2] for r in result]
    table["right_width"] = table.gap.abs() < 0.05
    table.to_csv("results/policy.csv", index=False, float_format="%.4f")
    keys = ["setting", "input", "start", "data"]
    print(table.groupby(keys)[["right_width", "held", "delivered"]].mean().round(3).to_string())
    print(table.groupby(keys + ["seed"]).delivered.mean().unstack().round(2).to_string())
    summary = table.groupby(keys)[["right_width", "held", "delivered"]].mean().round(4).reset_index()
    Path("results/policy.json").write_text(json.dumps(summary.to_dict("records"), indent=1))


if __name__ == "__main__":
    main()
