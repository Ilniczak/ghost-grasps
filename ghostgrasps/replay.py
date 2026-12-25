"""Step 4. Replay the recorded hand in MuJoCo, with fingers that do exactly what the gripper signal says.

The hand follows the recorded path. A half-litre bottle stands where the hand closes and a basket where it
opens. The scene is a simple model, not a copy of the real one: finger contact was tuned on 25 healthy
episodes that are left out of the results, and then frozen.

    python -m ghostgrasps.replay        # 156 ghost grasps before and after the repair, 285 healthy episodes
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

from . import hub, reader, repair

TASK, HAND = "mid-train/bottle_water", "right"
FINGER = 0.15  # finger length [m]
PIVOT = 0.002  # half distance between the finger pivots [m]
HALF_OPENING = np.deg2rad(45)  # one finger at jaw = 1; the paper gives 90 degrees for both
PAD_STIFFNESS = 4.0  # [Nm/rad]
WRAP = 0.25  # how far the soft pad curls around the object [rad]
FRICTION = 1.4  # rubber on plastic
RADIUS, HEIGHT, MASS = 0.0325, 0.20, 0.52  # half-litre bottle
ABOVE = 0.09  # the bottle is gripped 9 cm above its base
TUNED_ON = range(185, 480, 12)
HEALTHY = range(181, 491)  # the same bottle as in the ghost grasps


def rotation(r6):
    """6D rotation (two matrix columns) to 3x3 matrices."""
    m = r6.reshape(-1, 3, 2)
    a = m[..., 0] / np.linalg.norm(m[..., 0], axis=-1, keepdims=True)
    b = m[..., 1] - (a * m[..., 1]).sum(-1, keepdims=True) * a
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)


def grasp_and_release(jaw):
    """Frames where the hand has just closed on the object and where it starts to let go."""
    closing = int(np.argmin(np.gradient(jaw)[: int(0.8 * len(jaw))]))
    hold = jaw[min(closing + 15, len(jaw) - 1)]
    opening = np.flatnonzero(jaw[closing + 20 :] > hold + 0.02)
    return closing + 8, closing + 20 + int(opening[0]) if len(opening) else len(jaw) - 10


def scene(obj, stand, basket):
    def pad(y, z, tilt):
        return (f'<geom type="box" size=".014 .005 .013" pos="0 {y} {z}" euler="{tilt} 0 0" rgba=".96 .55 .1 1" mass=".005" '
                f'friction="{FRICTION} .03 .002" solref=".01 1" solimp=".8 .95 .004" condim="6"/>')

    def finger(name, side):
        curl = side * 0.012 * np.sin(WRAP)
        return f'''<body name="{name}" pos="0 {side * PIVOT} {-FINGER}">
          <joint name="{name}" axis="{-side} 0 0" range="0 {HALF_OPENING}" damping=".05" armature=".002"/>
          <geom type="capsule" fromto="0 0 0 0 {side * .012} {FINGER * .55}" size=".009" rgba=".95 .95 .93 1" contype="0" conaffinity="0" mass=".02"/>
          <body name="{name}_pad" pos="0 {side * .006} {FINGER * .86}">
            <joint name="{name}_pad" axis="1 0 0" range="-.8 .8" stiffness="{PAD_STIFFNESS}" damping=".02"/>
            {pad(0, 0, 0)}{pad(-curl, .024, side * WRAP)}{pad(-curl, -.024, -side * WRAP)}</body></body>'''

    def wall(x, y, sx, sy):
        return f'<geom type="box" pos="{basket[0] + x} {basket[1] + y} {basket[2] + .05}" size="{sx} {sy} .05" rgba=".12 .13 .15 .55"/>'

    ghostly = 'contype="0" conaffinity="0"'
    return f'''<mujoco><compiler angle="radian"/><option timestep=".002" integrator="implicitfast" cone="elliptic" impratio="10"/>
    <visual><global offwidth="1280" offheight="1280"/><headlight ambient=".45 .45 .45" diffuse=".35 .35 .35" specular="0 0 0"/><quality shadowsize="4096"/></visual>
    <asset><texture type="skybox" builtin="flat" rgb1=".95 .95 .94" rgb2=".95 .95 .94" width="32" height="192"/></asset>
    <worldbody><light pos="{stand[0] + .4} {stand[1] - .6} {stand[2] + 1.6}" dir="-.25 .35 -1" diffuse=".55 .55 .55" castshadow="true"/>
      <geom type="plane" pos="0 0 {basket[2] - .012}" size="4 4 .1" rgba=".86 .86 .84 1"/>
      <geom type="cylinder" pos="{stand[0]} {stand[1]} {stand[2] - .01}" size=".05 .01" rgba=".72 .73 .75 1" friction=".6 .01 .001"/>
      <geom type="cylinder" pos="{stand[0]} {stand[1]} {(stand[2] - .02 + basket[2] - .012) / 2}" size=".012 {(stand[2] - .008 - basket[2]) / 2}" rgba=".72 .73 .75 1" {ghostly}/>
      <geom type="box" pos="{basket[0]} {basket[1]} {basket[2] - .004}" size=".17 .13 .004" rgba=".12 .13 .15 1"/>
      {wall(.17, 0, .004, .13)}{wall(-.17, 0, .004, .13)}{wall(0, .13, .17, .004)}{wall(0, -.13, .17, .004)}
      <body name="hand" mocap="true"/>
      <body name="gripper"><freejoint/>
        <geom type="box" size=".03 .045 .035" pos="0 0 {-FINGER - .035}" rgba=".95 .95 .93 1" mass=".3" {ghostly}/>
        <geom type="cylinder" size=".03 .012" pos="-.05 0 {-FINGER - .05}" euler="0 1.5708 0" rgba=".25 .25 .27 1" mass=".05" {ghostly}/>
        {finger('a', 1)}{finger('b', -1)}</body>
      <body name="bottle" pos="{obj[0]} {obj[1]} {stand[2] + HEIGHT / 2 + .001}"><freejoint/>
        <geom type="cylinder" size="{RADIUS} {HEIGHT * .36}" pos="0 0 {-HEIGHT * .14}" rgba=".35 .65 .9 .75" mass="{MASS}" friction=".9 .01 .001" condim="4"/>
        <geom type="ellipsoid" size="{RADIUS * 1.02} {RADIUS * 1.02} .03" pos="0 0 {HEIGHT * .21}" rgba=".35 .65 .9 .75" mass=".001" {ghostly}/>
        <geom type="cylinder" size=".014 .022" pos="0 0 {HEIGHT * .4}" rgba=".95 .95 1 1" mass=".001" {ghostly}/></body></worldbody>
    <equality><weld body1="hand" body2="gripper" solref=".004 1" solimp=".95 .99 .001"/></equality>
    <contact><exclude body1="a_pad" body2="b_pad"/></contact>
    <actuator><position joint="a" kp="40" kv=".6" forcerange="-1.2 1.2"/><position joint="b" kp="40" kv=".6" forcerange="-1.2 1.2"/></actuator></mujoco>'''


def replay(pose, jaw, grasp, release, on_frame=None):
    """pose: xyz + 6D rotation per 30 Hz frame. Returns whether the bottle stayed in the hand and reached the basket."""
    position, turn = pose[:, :3], rotation(pose[:, 3:9])
    stand = position[grasp] - [0, 0, ABOVE]
    basket = position[release].copy()
    basket[2] = min(basket[2] - ABOVE - 0.02, stand[2] - 0.12)
    model = mujoco.MjModel.from_xml_string(scene(position[grasp], stand, basket))
    data = mujoco.MjData(model)
    quat = np.zeros((len(pose), 4))
    for i in range(len(pose)):
        mujoco.mju_mat2Quat(quat[i], turn[i].ravel())
        if i and quat[i] @ quat[i - 1] < 0:
            quat[i] *= -1
    data.mocap_pos[0], data.mocap_quat[0] = position[0], quat[0]
    at = model.jnt_qposadr[model.body("gripper").jntadr[0]]
    data.qpos[at : at + 3], data.qpos[at + 3 : at + 7] = position[0], quat[0]
    for name in "ab":
        data.joint(name).qpos[0] = jaw[0] * HALF_OPENING
    mujoco.mj_forward(model, data)
    bottle, steps, track = model.body("bottle").id, round(1 / hub.FPS / model.opt.timestep), []
    for i in range(len(pose) - 1):
        for k in range(steps):
            u = k / steps
            data.mocap_pos[0] = (1 - u) * position[i] + u * position[i + 1]
            q = (1 - u) * quat[i] + u * quat[i + 1]
            data.mocap_quat[0] = q / np.linalg.norm(q)
            data.ctrl[:] = ((1 - u) * jaw[i] + u * jaw[i + 1]) * HALF_OPENING
            mujoco.mj_step(model, data)
        track.append(data.xpos[bottle].copy())
        if on_frame:
            on_frame(model, data, i)
    track = np.array(track)
    apart = np.linalg.norm(track - position[1:], axis=1)
    x, y, _ = np.abs(track[-1] - basket)
    return dict(
        held=bool((apart[grasp : release - 2] < 0.12).all()),
        delivered=bool(x < 0.17 and y < 0.13 and track[-1][2] < stand[2] + 0.05 and np.linalg.norm(track[-1] - track[0]) > 0.1),
        basket=basket, stand=stand, track=track,
    )


def run(job):
    """job: (label..., pose, jaw that drives the fingers, jaw that marks grasp and release)"""
    *label, pose, jaw, truth = job
    out = replay(pose, jaw, *grasp_and_release(truth))
    return (*label, out["held"], out["delivered"])


def restored(task=TASK):
    patch = pd.read_parquet(repair.PATCH)
    return {int(e): g.gripper.to_numpy() for e, g in patch[patch.task == task].groupby("episode_index")}


def main():
    state, fixed, column = hub.table(TASK), restored(), hub.JAW[HAND]
    healthy = [e for e in HEALTHY if e not in TUNED_ON and np.ptp(state[e][:, column]) > 0.12 and len(state[e]) > 90]
    model, seen = reader.load(), {}
    for ep, i, pictures in hub.clips(TASK, HAND, healthy):
        seen[ep] = repair.smooth(i, reader.read(model, pictures), len(state[ep]))
    error = np.concatenate([seen[e] - state[e][:, column] for e in healthy])
    print(f"camera against a working sensor, {len(healthy)} healthy episodes: mean error {np.abs(error).mean():.4f} of the full opening")
    jobs = []
    for ep in healthy:
        pose, jaw = state[ep][:, hub.HAND_POSE[HAND]], state[ep][:, column]
        jobs += [(ep, "healthy, sensor", pose, jaw, jaw), (ep, "healthy, camera", pose, seen[ep], jaw)]
    for ep, jaw in fixed.items():
        pose = state[ep][:, hub.HAND_POSE[HAND]]
        jobs += [(ep, "ghost, as published", pose, state[ep][:, column], jaw), (ep, "ghost, repaired", pose, jaw, jaw)]
    with ProcessPoolExecutor() as pool:
        table = pd.DataFrame(pool.map(run, jobs, chunksize=8), columns=["ep", "data", "held", "delivered"])
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/replay.csv", index=False)
    print(table.groupby("data")[["held", "delivered"]].agg(["sum", "size", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
