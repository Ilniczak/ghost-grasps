"""Reads LeRobot v3 data straight from the Hugging Face Hub, without downloading whole videos."""
import io
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

SOFT_YUBI = "LuteCorp/soft-yubi-100h"
CACHE = Path(os.environ.get("GHOST_CACHE", "cache"))
FPS = 30
WIDTH, HEIGHT = 128, 96
HANDS = ("left", "right")
JAW = {"left": 9, "right": 19}  # columns of the 20 numbers in observation.state
HAND_POSE = {"left": slice(0, 9), "right": slice(10, 19)}  # xyz + 6D rotation


def url(path, repo=SOFT_YUBI):
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def patiently(job, waits=(3, 10, 30, 60)):
    """Run a download, and wait and repeat when the connection drops."""
    for wait in waits:
        try:
            return job()
        except (OSError, av.FFmpegError):
            time.sleep(wait)
    return job()


def fetch(path, repo=SOFT_YUBI):
    return patiently(lambda: urllib.request.urlopen(url(path, repo), timeout=120).read())


def files(repo=SOFT_YUBI):
    """Every file name in the dataset repository."""
    info = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=60).read())
    return [f["rfilename"] for f in info["siblings"]]


def states(source):
    """Episode number and state vector of every frame in one LeRobot data file."""
    t = pq.read_table(source, columns=["episode_index", "observation.state"])
    column = t["observation.state"].combine_chunks()
    return t["episode_index"].to_numpy(), column.flatten().to_numpy(zero_copy_only=False).reshape(len(column), -1)


def table(task, keep=True):
    """Hand poses and grippers of one task: {episode: one row of 20 numbers per frame}. `keep` caches it on disk."""
    out = CACHE / "data" / f"{task.replace('/', '__')}.npz"
    if out.exists():
        z = np.load(out)
        ep, state = z["ep"], z["state"]
    else:
        raw = io.BytesIO(fetch(f"{task}/data/chunk-000/file-000.parquet"))
        ep, state = states(raw)
        if keep:
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, ep=ep, state=state)
    edge = np.r_[0, np.flatnonzero(np.diff(ep)) + 1, len(ep)]
    return {int(ep[a]): state[a:b] for a, b in zip(edge[:-1], edge[1:])}


def jaws(task):
    """Only the two grippers of one task, cached: {episode: (left, right) per frame}."""
    out = CACHE / "jaws" / f"{task.replace('/', '__')}.npz"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        whole = table(task, keep=False)
        np.savez_compressed(out, ep=list(whole), size=[len(s) for s in whole.values()],
                            jaw=np.concatenate([s[:, [JAW[h] for h in HANDS]] for s in whole.values()]))
    z = np.load(out)
    return dict(zip(z["ep"].tolist(), np.split(z["jaw"], np.cumsum(z["size"])[:-1])))


def episodes(task):
    """Where each episode sits inside the wrist video files."""
    out = CACHE / "meta" / f"{task.replace('/', '__')}.parquet"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        keys = [f"videos/observation.images.wrist_{hand}/{k}" for hand in HANDS for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
        raw = io.BytesIO(fetch(f"{task}/meta/episodes/chunk-000/file-000.parquet"))
        pd.read_parquet(raw, columns=["episode_index", *keys]).to_parquet(out)
    return pd.read_parquet(out).set_index("episode_index")


def _stream(task, hand, rows):
    """Decode consecutive episodes of one video file. Yields (episode, frame number, picture)."""
    key = f"videos/observation.images.wrist_{hand}/"
    first = rows.iloc[0]
    name = f"chunk-{int(first[key + 'chunk_index']):03d}/file-{int(first[key + 'file_index']):03d}.mp4"
    start, stop = rows[key + "from_timestamp"].values, rows[key + "to_timestamp"].values
    with av.open(url(f"{task}/videos/observation.images.wrist_{hand}/{name}"), timeout=60) as video:
        stream = video.streams.video[0]
        video.seek(int(max(0, start[0] - 0.01) / stream.time_base), stream=stream)
        w = 0
        for frame in video.decode(stream):
            now = frame.time + 1e-3
            while w < len(rows) and now >= stop[w]:
                w += 1
            if w == len(rows):
                return
            if now >= start[w]:
                yield int(rows.index[w]), round((frame.time - start[w]) * FPS), frame


def clips(task, hand, wanted, step=1, workers=6):
    """Small wrist-camera pictures, one episode at a time: (episode, frame numbers, uint8 pictures).

    `step` keeps every n-th frame. Episodes are fetched once and cached as JPEG."""
    folder = CACHE / "clips" / task.replace("/", "__") / hand

    def path(ep):
        full = folder / "every_1" / f"{ep:05d}.npz"
        return full if full.exists() else folder / f"every_{step}" / f"{ep:05d}.npz"

    missing = [e for e in wanted if not path(e).exists()]
    if missing:
        path(missing[0]).parent.mkdir(parents=True, exist_ok=True)
        rows = episodes(task).loc[sorted(missing)]
        key = f"videos/observation.images.wrist_{hand}/"
        jobs = []
        for _, group in rows.groupby([key + "chunk_index", key + "file_index"]):
            # one job covers neighbouring episodes, so the decoder does not run through long gaps
            runs = np.split(np.arange(len(group)), np.flatnonzero(np.diff(group.index) > 3) + 1)
            jobs += [group.iloc[r[a : a + 25]] for r in runs for a in range(0, len(r), 25)]

        def decode(rows):
            found = {}
            for ep, i, frame in _stream(task, hand, rows):
                if i % step == 0:
                    jpeg = io.BytesIO()
                    frame.to_image(width=WIDTH, height=HEIGHT).save(jpeg, "JPEG", quality=90)
                    found.setdefault(ep, []).append((i, jpeg.getvalue()))
            return found

        def save(rows):
            found = patiently(lambda: decode(rows))
            for ep, frames in found.items():
                size = [len(j) for _, j in frames]
                data = np.frombuffer(b"".join(j for _, j in frames), "u1")
                np.savez(path(ep), i=[i for i, _ in frames], size=size, data=data)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(save, jobs))
    for ep in wanted:
        yield ep, *_load(path(ep), step)


def _load(path, step):
    z = np.load(path)
    edge, data = np.r_[0, np.cumsum(z["size"])], z["data"].tobytes()
    keep = np.flatnonzero(z["i"] % step == 0)
    pictures = [np.asarray(Image.open(io.BytesIO(data[edge[k] : edge[k + 1]]))) for k in keep]
    return z["i"][keep], np.stack(pictures)
