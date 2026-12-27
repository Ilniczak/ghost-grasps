# Ghost grasps

[![tests](https://github.com/Ilniczak/ghost-grasps/actions/workflows/tests.yml/badge.svg)](https://github.com/Ilniczak/ghost-grasps/actions/workflows/tests.yml)

In 779 demonstrations from Lute's [soft-yubi-100h](https://huggingface.co/datasets/LuteCorp/soft-yubi-100h), the hand
picks something up and carries it away while the gripper sensor reports one constant number. The camera sees the grasp,
the data does not.

This repository finds those episodes, reads the missing signal from the wrist camera, and tests what the error does to
a robot that learns from the data.

![Left: a real hand grips a bottle. Middle: replay of the published data, the fingers stay open. Right: replay after the repair, the bottle lands in the basket.](media/ghost-grasps.gif)

[Full film, 20 seconds](media/ghost-grasps.mp4)

| | Published data | After the repair |
|---|---|---|
| Ghost grasps in `bottle_water` that put the bottle in the basket when replayed in simulation | 0 of 156 | **141 of 156** |

Healthy recordings of the same bottle succeed in 273 of 285 replays, so the repair brings the broken ones close to normal.

## Check one yourself

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ghostgrasps.check mid-train/bottle_water 97
```

It streams one clip from Hugging Face, reads the jaw from the picture and draws both signals:

![Six wrist-camera frames of a bottle being picked up, above a chart: the sensor is flat at 1.0 while the camera shows the jaw opening, closing on the bottle and letting go.](media/check.png)

Try `mid-train/mirror_clean_spray 476` or `mid-train/sealant_remover 216` for the other two tasks.

## What is broken

I checked the gripper signal in all 51,118 episodes. A working encoder always jitters in the last digits, even when the
hand rests. In 1,341 episodes one gripper holds a single value from the first frame to the last.

| Task | Hand | Episodes | Stuck at | The hand is |
|---|---|---|---|---|
| `mirror_clean_spray` | right | 412-803 and 972-1091 | 1.0, then 0.0 | grasping (511 episodes, 41% of the task) |
| `bottle_water` | right | 25-180 | 1.0 | grasping (156 episodes, 18% of the task) |
| `sealant_remover` | right | 202-273 and 295-334 | 1.0 | grasping (112 episodes, 14% of the task) |
| `bottle_water` | right | 0-24 | 1.0 | resting, the left hand works |
| `crackers` | left | 687-814 | 1.0 | resting |
| `wrench` | left | 497-904 | 0.0 | resting |

The first three rows are the ghost grasps: 779 episodes, 1.29 hours. (Episode 429 of `mirror_clean_spray` is not
counted, because there the left jaw moved a little too.) The broken episodes sit next to each other, which
points to a fault that lasted a whole recording session. I don't know its cause.

The dataset's quality filter rejects episodes in which sensor messages stop arriving. Here they kept arriving, every one
with the same legal value, so the episodes passed.

## How the repair works

1. **Find** (`scan.py`). One constant value for a whole episode means a dead sensor. This step needs no video and works
   on other LeRobot v3 datasets: `python -m ghostgrasps.scan --repo lerobot/aloha_static_cups_open`.
2. **Look** (`reader.py`). A small network reads the jaw opening from the lower part of the wrist picture. It learned from
   healthy episodes of 46 tasks. On eight tasks it never saw, including the three broken ones, its mean error is 1.3% to
   2.5% of the full opening. On 88 resting hands it reported 0 grasps.
3. **Repair** (`repair.py`). The reading replaces the dead signal in `observation.state` and `action`.
4. **Replay** (`replay.py`). A hand in MuJoCo follows the recorded path, and its fingers do exactly what the signal says.

As a control, I also replaced the working sensor with the camera reading in the 285 healthy episodes. The replay succeeded in
272 cases, against 273 with the sensor.

## What a robot learns from it

I trained the same small network to close the gripper three times: on the data as published, with the ghost grasps dropped, and with
them repaired. Then it drove the simulated fingers through 71 recordings it had not seen. Each number is the share of bottles
that reached the basket, averaged over three training runs. For scale, the
recorded human grip delivers the bottle in 59 of the 66 test recordings (89%) that I had not used to tune the simulator.

| Training data | Sees camera and jaw, starts at rest | Same, starts with the hand open | Sees only the camera | Camera and jaw, only 40 healthy episodes |
|---|---|---|---|---|
| As published | 40% | 0% | 39% | 25% |
| Ghost grasps dropped | 50% | 50% | 63% | 37% |
| Ghost grasps repaired | 47% | 42% | 56% | 31% |

The ghost grasps hurt. With them in the training set the robot delivers fewer bottles in every column, and when it starts with the hand open
it never closes it: the data taught it that an open gripper stays open.

Repairing them did not beat throwing them out. Dropping the episodes scored slightly higher in all four columns, and single
training runs differ a lot (the repaired data with 40 healthy episodes gave 49%, 35% and 7%). For training on this one task I would
simply drop them. The repair is useful when you need the recordings themselves, for example to replay them.

The [paper](https://arxiv.org/abs/2611.03779) behind the dataset reports that its robot failed most often on the bottle,
because it did not close the gripper tightly enough. My result fits that description, but it does not prove the cause: the paper does
not say which bottle recordings were used, and my network is far smaller than theirs.

## Fix your copy of the dataset

```bash
.venv/bin/python -m ghostgrasps.repair --apply path/to/soft-yubi-100h
```

This rewrites the right gripper in the 779 episodes and leaves everything else as it was. The values are in
[`patch/`](patch), one per frame, if you prefer to join them yourself. The per-episode statistics in `meta/` are not updated, so
recompute them before training. If you would rather drop the episodes, the list is in
[`results/ghosts.csv`](results/ghosts.csv).

## Limits

- The restored value is an estimate from the picture. It gives the width of the opening, not the squeeze force.
- The simulation is a simple model of a hand, a bottle and a basket. I tuned the finger contact on 25 healthy episodes, left
  them out of the results and then froze it. I also replaced the shelf I had first drawn with a small stand, because the
  recorded path went through it. The scene is the same for every version of the data.
- The policy test covers one task and one hand. The pictures and the arm motion come from the recording, so the
  network controls only the gripper.
- Nothing here was tested on a physical robot.

## Repeat everything

```bash
.venv/bin/python -m ghostgrasps.scan --out results/scan.csv   # reads 1.8 GB, keeps only the table
.venv/bin/python -m ghostgrasps.reader                        # trains the camera reader
.venv/bin/python -m ghostgrasps.reader --idle                 # false alarms on resting hands
.venv/bin/python -m ghostgrasps.repair                        # writes the patch
.venv/bin/python -m ghostgrasps.replay                        # simulator test
.venv/bin/python -m ghostgrasps.policy                        # what a robot learns
.venv/bin/python -m ghostgrasps.film                          # makes the film
.venv/bin/python -m pytest                                    # 8 fast tests, no download
```

It ran on an Apple M3 laptop with 16 GB of memory. Videos are streamed, and only small frames are kept in `cache/` (about 1.5 GB).

## Credits and licence

The dataset and the gripper are the work of Kobi Kelemen, Tomasz Niedziałkowski, Marcin Paszczak and Victoriano Montesinos
at Lute, who published about 100 hours of recordings for anyone to check.

[robot-data-curation](https://github.com/mgierlach/robot-data-curation) by mgierlach audited the same dataset earlier and
found duplicated episodes and tracking errors. It does not cover the dead grippers.

The physics engine is [MuJoCo](https://mujoco.org).

The code is © 2026 Dominik Ilnicki, under the [MIT license](LICENSE), and was written with Claude Code. Files made from the dataset
(patch, film, results and network weights) stay under its [noncommercial license](DATA_LICENSE.md).
Required Notice: Copyright 2026 The soft-yubi Authors
