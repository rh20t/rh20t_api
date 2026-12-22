"""Shared helpers of the RH20T replication checks."""
import glob
import os

import numpy as np
from transforms3d.axangles import mat2axangle
from transforms3d.euler import mat2euler
from transforms3d.quaternions import mat2quat, quat2mat

DATA = os.environ.get("RH20T_DATA", "/data")
OUT = os.environ.get("RH20T_OUT", "/out")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def pose_to_mat(pose):
    mat = np.eye(4)
    mat[:3, :3] = quat2mat(pose[3:7])
    mat[:3, 3] = pose[:3]
    return mat


def angle_deg(rot_a, rot_b):
    cos = (np.trace(rot_a.T @ rot_b) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def mean_rotation(rotations):
    u, _, vt = np.linalg.svd(np.sum(rotations, axis=0))
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def raw_tcp_vector(mat, conf):
    """Robot-convention TCP record (what cam_*/tcp/*.npy held) of a base-frame pose."""
    pos, rot = mat[:3, 3], mat[:3, :3]
    if conf.robot == "flexiv":
        value = np.concatenate([pos, mat2quat(rot)])
    elif conf.robot == "kuka":
        value = np.concatenate([pos * 1000, mat2euler(rot)])
    else:
        if conf.robot == "franka":
            rot = rot @ np.diag([1.0, -1.0, -1.0])
        axis, angle = mat2axangle(rot)
        value = np.concatenate([pos, np.asarray(axis) * angle])
    record = np.zeros(32)
    record[conf.robot_tcp_field[0]:conf.robot_tcp_field[1]] = value
    return record


def scenes(source, cfg):
    return sorted(glob.glob(os.path.join(DATA, source, f"RH20T_cfg{cfg}", "task_*")))


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def adapt_new_release(cfg, scene_name, work):
    """Arrange one scene of the 320x180 release in the folder layout the API reads.

    New release: RH20T_color/<scene>/cam_x/color/{color.mp4,timestamps.npy}, with the
    calibration and low-dimensional data in separate archives; timestamps.npy is a plain
    array. The API and extract.py expect <scene>/cam_x/{color.mp4,timestamps.npy} beside
    transformed/ and calib/, and timestamps.npy holding {"color": [...]}.
    """
    top = os.path.join(work, f"RH20T_cfg{cfg}")
    dest = os.path.join(top, scene_name)
    link(os.path.join(DATA, "calib", f"RH20T_cfg{cfg}", "calib"), os.path.join(top, "calib"))
    low = os.path.join(DATA, "lowdim", f"RH20T_cfg{cfg}", scene_name)
    for item in ("transformed", "metadata.json", "audio_mixed"):
        link(os.path.join(low, item), os.path.join(dest, item))
    for color in glob.glob(os.path.join(DATA, "color", f"RH20T_cfg{cfg}", scene_name, "cam_*", "color")):
        cam = os.path.basename(os.path.dirname(color))
        stamps = os.path.join(color, "timestamps.npy")
        if not os.path.exists(stamps) or not os.path.exists(os.path.join(color, "color.mp4")):
            continue
        link(os.path.join(color, "color.mp4"), os.path.join(dest, cam, "color.mp4"))
        values = [int(v) for v in np.load(stamps, allow_pickle=False)]
        np.save(os.path.join(dest, cam, "timestamps.npy"), {"color": values}, allow_pickle=True)
    return dest
