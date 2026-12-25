"""Makes media/ghost-grasps.mp4 and the short gif in the README.

    python -m ghostgrasps.film
"""
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
import pandas as pd
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from . import hub
from .replay import HAND, TASK, grasp_and_release, replay, restored

EPISODE = 97
BLUE, ORANGE, INK, MUTED, LINE = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
W, H = 1280, 720
PANEL_W, PANEL_H = 400, 300
NOTICE = "Wrist video: soft-yubi-100h, PolyForm Noncommercial 1.0.0. Required Notice: Copyright 2026 The soft-yubi Authors"


def font(size, bold=False):
    name = font_manager.findfont(font_manager.FontProperties(family=["Helvetica Neue", "Arial", "DejaVu Sans"], weight="bold" if bold else "normal"))
    return ImageFont.truetype(name, size)


def simulate(job):
    """Render one replay. job: (pose, jaw for the fingers, jaw that marks grasp and release, width, height, camera distance)"""
    pose, jaw, truth, width, height, distance = job
    pictures, tools = [], {}

    def shoot(model, data, i):
        if not tools:
            camera = mujoco.MjvCamera()
            stand, basket = model.geom_pos[1], model.geom_pos[3]
            camera.lookat[:] = (stand + basket) / 2 + [0, 0, 0.09]
            camera.distance, camera.azimuth, camera.elevation = distance, 60, -14
            tools.update(camera=camera, view=mujoco.Renderer(model, height, width))
        tools["view"].update_scene(data, tools["camera"])
        pictures.append(tools["view"].render().copy())

    out = replay(pose, jaw, *grasp_and_release(truth), on_frame=shoot)
    tools["view"].close()
    return np.stack(pictures), out["delivered"]


def trace(draw, box, recorded, seen, k):
    """The two gripper signals up to frame k."""
    x0, y0, x1, y1 = box

    def px(i):
        return x0 + (x1 - x0) * i / (len(recorded) - 1)

    def py(v):
        return y1 - (y1 - y0) * v

    for v, name in ((0, "closed"), (1, "open")):
        draw.line([(x0, py(v)), (x1, py(v))], fill=LINE, width=1)
        draw.text((x0 - 12, py(v)), name, fill=MUTED, font=font(16), anchor="rm")
    for signal, colour, name, dy in ((recorded, ORANGE, "gripper sensor, as published", 18), (seen, BLUE, "gripper read from the camera", -18)):
        points = [(px(i), py(signal[i])) for i in range(k + 1)]
        if len(points) > 1:
            draw.line(points, fill=colour, width=4, joint="curve")
        x, y = points[-1]
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=colour, outline="white", width=2)
        near_end = x > x1 - 300
        draw.text((x + (-12 if near_end else 14), y + dy), name, fill=INK, font=font(17), anchor="rm" if near_end else "lm")


def one_episode(state, fixed, ep=EPISODE):
    pose, published, repaired = state[ep][:, hub.HAND_POSE[HAND]], state[ep][:, hub.JAW[HAND]], fixed[ep]
    real = {i: f.to_ndarray(format="rgb24") for _, i, f in hub._stream(TASK, HAND, hub.episodes(TASK).loc[[ep]])}
    with ProcessPoolExecutor(2) as pool:
        (before, _), (after, _) = pool.map(simulate, [(pose, j, repaired, PANEL_W * 2, PANEL_H * 2, 0.92) for j in (published, repaired)])
    left = [(W - 3 * PANEL_W - 2 * 16) // 2 + c * (PANEL_W + 16) for c in range(3)]
    names = ("What the wrist camera saw", "Replay of the published data", "Replay after the repair")
    for k in range(len(before)):
        page = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(page)
        draw.text((left[0], 34), "The camera sees a grasp. The gripper sensor says the hand stayed open.", fill=INK, font=font(29, True), anchor="lm")
        for x, name, picture in zip(left, names, (real[min(k, max(real))], before[k], after[k])):
            draw.text((x, 82), name, fill=INK, font=font(19), anchor="lm")
            page.paste(Image.fromarray(picture).resize((PANEL_W, PANEL_H), Image.LANCZOS), (x, 102))
        trace(draw, (left[0] + 80, 470, left[2] + PANEL_W - 20, 640), published, repaired, k)
        draw.text((left[0], 696), f"soft-yubi-100h, {TASK}, episode {ep}. {NOTICE}", fill=MUTED, font=font(13), anchor="lm")
        yield np.asarray(page)


def many_episodes(state, fixed, columns=6, rows=4, seconds=8):
    results = pd.read_csv("results/replay.csv").groupby("data").delivered.agg(["sum", "size"])
    pick = np.array(sorted(fixed))[np.linspace(0, len(fixed) - 1, columns * rows).astype(int)]
    w, h = 100, 125
    jobs = [(state[e][:, hub.HAND_POSE[HAND]], j, fixed[e], w * 2, h * 2, 1.15) for kind in range(2) for e in pick
            for j in [fixed[e] if kind else state[e][:, hub.JAW[HAND]]]]
    with ProcessPoolExecutor(5) as pool:
        takes = [t for t, _ in pool.map(simulate, jobs, chunksize=2)]
    total = seconds * hub.FPS
    for k in range(total + 45):
        page = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(page)
        for kind, (title, key) in enumerate((("Published data", "ghost, as published"), ("Repaired data", "ghost, repaired"))):
            x0 = 12 + kind * (columns * w + 40) + 8
            good, size = results.loc[key]
            draw.text((x0, 40), title, fill=INK, font=font(29, True), anchor="lm")
            draw.text((x0, 78), f"{int(good)} of {size} bottles reach the basket", fill=INK, font=font(21), anchor="lm")
            for c in range(columns * rows):
                take = takes[kind * columns * rows + c]
                picture = take[min(len(take) - 1, int(len(take) * k / total))]
                page.paste(Image.fromarray(picture).resize((w - 3, h - 3), Image.LANCZOS), (x0 + c % columns * w, 106 + c // columns * (h + 8)))
        draw.text((20, 680), f"{columns * rows} of the {len(fixed)} ghost grasps in {TASK}, replayed in MuJoCo. "
                  "Same recorded hand motion on both sides; only the gripper signal differs.", fill=MUTED, font=font(15), anchor="lm")
        yield np.asarray(page)


def write(path, frames):
    out = imageio_ffmpeg.write_frames(str(path), (W, H), fps=hub.FPS, codec="libx264", output_params=["-crf", "20", "-preset", "medium"], macro_block_size=8)
    out.send(None)
    for frame in frames:
        out.send(np.ascontiguousarray(frame))
    out.close()


def main():
    state, fixed = hub.table(TASK), restored()
    media = Path("media")
    media.mkdir(exist_ok=True)
    first = list(one_episode(state, fixed))
    first += [first[-1]] * 30
    write(media / "ghost-grasps.mp4", first + list(many_episodes(state, fixed)))
    write(hub.CACHE / "first.mp4", first)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(hub.CACHE / "first.mp4"), "-vf",
                    "fps=12,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(media / "ghost-grasps.gif")], check=True)
    Image.fromarray(first[len(first) // 2]).save(hub.CACHE / "still.png")


if __name__ == "__main__":
    main()
