"""Fast checks that need no download."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ghostgrasps import reader, repair, replay, scan


def table(*episodes):
    """episodes: gripper signals, one array each"""
    ep = np.concatenate([np.full(len(x), e) for e, x in enumerate(episodes)])
    rows = scan.summarise("task", ep, np.concatenate(episodes)[:, None], {"right": 0})
    t = pd.DataFrame(rows, columns=scan.COLUMNS)
    t["dead"] = (t["values"] == 1) & (t.frames >= scan.SHORT)
    return t


def test_a_stuck_sensor_is_dead_and_an_idle_hand_is_not():
    rng = np.random.default_rng(0)
    idle = 0.06 + rng.normal(0, 0.0005, 90)
    t = table(np.ones(90), idle, np.zeros(90), np.ones(5))
    assert t.dead.tolist() == [True, False, True, False]  # the last one is too short to judge


def test_neighbouring_dead_episodes_form_one_block():
    live = np.linspace(0, 1, 60)
    b = scan.blocks(table(np.ones(60), np.ones(60), live, np.ones(60)))
    assert b[["first", "last", "episodes"]].values.tolist() == [[0, 1, 2], [3, 3, 1]]


def test_gripper_channels_are_found_by_name():
    info = {"features": {"observation.state": {"names": {"motors": ["x", "left_gripper", "y", "Right_Jaw"]}}}}
    assert scan.gripper_columns(info) == {"left_gripper": 1, "Right_Jaw": 3}


def test_smooth_fills_gaps_and_keeps_the_width_of_the_grasp():
    i = np.array([k for k in range(100) if k % 7])
    clean = np.where(np.arange(100) < 50, 0.35, 0.24)
    noisy = clean[i] + np.random.default_rng(1).normal(0, 0.004, len(i))
    out = repair.smooth(i, noisy, 100)
    assert len(out) == 100 and np.abs(out[60:90] - 0.24).max() < 0.01


@pytest.mark.parametrize("fixed", [True, False])
def test_patch_changes_the_gripper_of_one_episode_and_nothing_else(tmp_path, fixed):
    folder = tmp_path / "mid-train" / "bottle" / "data" / "chunk-000"
    folder.mkdir(parents=True)
    ep, frame = np.repeat([0, 1], 4), np.tile(np.arange(4), 2)
    state = np.random.default_rng(2).random((8, 20)).astype("f4")
    state[4:, 19] = 1
    kind = pa.list_(pa.float32(), 20) if fixed else pa.list_(pa.float32())
    column = pa.array(state.tolist(), type=kind)
    pq.write_table(pa.table({"episode_index": ep, "frame_index": frame, "observation.state": column, "action": column}), folder / "file-000.parquet")
    jaw = np.array([0.1, 0.3, 0.2, 0.05], "f4")
    pd.DataFrame(dict(task="mid-train/bottle", episode_index=1, frame_index=range(4), hand="right", gripper=jaw)).to_parquet(tmp_path / "patch.parquet")
    assert repair.apply(tmp_path, tmp_path / "patch.parquet") == 1
    out = pq.read_table(folder / "file-000.parquet")
    assert out.schema.field("observation.state").type == kind
    new, action = (np.stack(out[c].to_numpy()) for c in ("observation.state", "action"))
    np.testing.assert_allclose(new[4:, 19], jaw)
    np.testing.assert_allclose(action[4:, 19], [0.3, 0.2, 0.05, 0.05])  # action[t] is state[t+1]
    new[4:, 19] = 1
    np.testing.assert_array_equal(new, state)


def carry():
    """A made-up hand that comes in, closes, lifts, moves half a metre and opens."""
    n = 210
    t = np.arange(n)
    x = np.interp(t, [0, 50, 90, 160, n], [-0.25, 0, 0, 0.4, 0.4])
    z = np.interp(t, [0, 90, 110, n], [0.5, 0.5, 0.6, 0.6])
    pose = np.zeros((n, 9), "f4")
    pose[:, 0], pose[:, 2] = x, z
    pose[:, 3:9] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])[:, :2].T.reshape(2, 3).T.reshape(-1)  # fingers point along x
    jaw = np.interp(t, [0, 40, 60, 75, 165, 175, n], [0.4, 0.4, 0.4, 0.235, 0.235, 0.45, 0.45])
    return pose, jaw


def test_the_bottle_is_carried_only_if_the_signal_closes_the_hand():
    pose, jaw = carry()
    grasp, release = replay.grasp_and_release(jaw)
    assert replay.replay(pose, jaw, grasp, release)["held"]
    assert not replay.replay(pose, np.ones_like(jaw), grasp, release)["held"]


def test_reader_takes_full_frames_or_cut_ones():
    model = reader.network().eval()
    full = np.random.default_rng(3).integers(0, 255, (3, 96, 128, 3), "u1")
    np.testing.assert_allclose(reader.read(model, full), reader.read(model, reader.fingers(full)), rtol=1e-5)
