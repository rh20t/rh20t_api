"""Checks C1-C4: loader, Table III rates, frame conversion and kinematics."""
import json
import os
import sys
import tempfile

import kinpy
import numpy as np

from common import (DATA, OUT, REPO, adapt_new_release, angle_deg, mean_rotation,
                    pose_to_mat, raw_tcp_vector, scenes)
from rh20t_api.configurations import load_conf, tcp_as_q
from rh20t_api.extract import convert_scene
from rh20t_api.online import RH20TOnline
from rh20t_api.scene import RH20TScene
from rh20t_api.utils import load_dict_npy

NEEDED = ("tcp.npy", "tcp_base.npy", "joint.npy", "gripper.npy", "force_torque.npy",
          "force_torque_base.npy", "high_freq_data.npy")


def complete(path, cfg):
    name = os.path.basename(path)
    cams = os.path.join(DATA, "color", f"RH20T_cfg{cfg}", name)
    return (all(os.path.exists(os.path.join(path, "transformed", f)) for f in NEEDED)
            and os.path.exists(os.path.join(path, "metadata.json")) and os.path.isdir(cams))


def mean_rate(stamps):
    stamps = np.unique(stamps)
    return 1000.0 * (len(stamps) - 1) / (stamps[-1] - stamps[0])


def rate(stamps):
    return 1000.0 / np.median(np.diff(np.sort(np.unique(stamps)))) if len(stamps) > 2 else float("nan")


class FixedOnline(RH20TOnline):
    """RH20TOnline that converts the calibration pose like RH20TScene does.

    Upstream loads calib/*/tcp.npy without the robot's preprocessor, so a KUKA pose stays
    in millimetres and a Franka rotation vector is read as Euler angles.
    """

    def _calc_base_world_mat(self):
        conf = self._conf
        if conf.robot in ("franka", "kuka"):
            pose = np.load(self._calib_file)
            self._tcp_calib = tcp_as_q(conf.calib_tcp_preprocessor(pose))
        super()._calc_base_world_mat()

    def __init__(self, calib_path, conf, serial):
        self._calib_file = os.path.join(calib_path, "tcp.npy")
        super().__init__(calib_path, conf, serial)


def check_loader(make_scene, joints, shared=False):
    """C1: every data getter of the README, at the start, middle and end of the scene.

    With shared=True all getters use one RH20TScene, which upstream cannot do (issue 17).
    """
    scene = make_scene()
    start, end = scene.start_timestamp, scene.end_timestamp
    problems = []
    fixed = [s for s in scene.serials if s in scene.tcp_aligned]
    getters = {
        "get_ft_aligned(base)": (lambda s, t: s.get_ft_aligned(t), 6),
        "get_ft_aligned(raw)": (lambda s, t: s.get_ft_aligned(t, zeroed=False), 6),
        "get_ft_aligned(cam)": (lambda s, t: s.get_ft_aligned(t, fixed[0]), 6),
        "get_tcp_aligned(base)": (lambda s, t: s.get_tcp_aligned(t), 7),
        "get_tcp_aligned(cam)": (lambda s, t: s.get_tcp_aligned(t, fixed[0]), 7),
        "get_joint_angles_aligned": (lambda s, t: s.get_joint_angles_aligned(t), joints),
        "get_gripper_command": (lambda s, t: s.get_gripper_command(t), 1),
        "get_gripper_info": (lambda s, t: s.get_gripper_info(t), 1),
    }
    for name, (getter, size) in getters.items():
        loader = scene if shared else make_scene()
        for when in (start, (start + end) // 2, end):
            try:
                value = np.atleast_1d(getter(loader, when))
                if value.shape != (size,) or not np.all(np.isfinite(value)):
                    problems.append(f"{name}: {value}")
            except Exception as error:  # noqa: BLE001 - report every kind of failure
                problems.append(f"{name}: {type(error).__name__}: {error}")
                break
    pairs = scene.get_image_path_pairs(start, ["color"])
    if not pairs or not all(os.path.exists(p) for v in pairs.values() for p in v):
        problems.append("get_image_path_pairs: missing file")
    if not os.path.exists(scene.get_audio_path()):
        problems.append("get_audio_path: missing file")
    if not all(np.shape(m) == (3, 4) for m in scene.intrinsics.values()):
        problems.append("intrinsics: wrong shape")
    if not all(np.shape(m) == (4, 4) for m in scene.extrinsics_base_aligned.values()):
        problems.append("extrinsics_base_aligned: wrong shape")
    return problems


def check_rates(scene, path, cfg):
    """C2: rates and sizes of Table III."""
    out = {"cameras": len(scene.serials), "in_hand": len(scene.in_hand_serials)}
    out["camera_hz"] = float(np.median([rate(v) for v in scene.low_freq_timestamps.values() if len(v) > 2]))
    out["camera_mean_hz"] = float(np.median([mean_rate(v) for v in scene.low_freq_timestamps.values() if len(v) > 2]))
    joint = load_dict_npy(os.path.join(path, "transformed", "joint.npy"))
    out["joint_hz"] = float(np.median([rate(list(v)) for v in joint.values() if len(v) > 2]))
    high = load_dict_npy(os.path.join(path, "transformed", "high_freq_data.npy"))
    if high.get("base"):
        out["ft_tcp_hz"] = float(rate([item["timestamp"] for item in high["base"]]))
        out["ft_tcp_mean_hz"] = float(mean_rate([item["timestamp"] for item in high["base"]]))
        out["ft_size"], out["tcp_size"] = len(high["base"][0]["zeroed"]), len(high["base"][0]["tcp"])
    tactile = os.path.join(path, "transformed", "tactile.npy")
    if cfg == 7 and os.path.exists(tactile):
        table = np.load(tactile)
        # 96 taxel values, a counter, the time of the previous image, the own time stamp
        out["tactile_values"] = table.shape[1] - 3
        out["tactile_hz"] = float(1000.0 * (len(table) - 1) / (table[-1, -1] - table[0, -1]))
    return out


def check_processing(scene, conf, online_class=RH20TOnline):
    """C3: raw robot records -> RH20TOnline -> compare with the released camera-frame files."""
    tcp_base, tcp_cam = scene.tcp_base_aligned, scene.tcp_aligned
    ft_base, ft_cam = scene.ft_base_aligned, scene.ft_aligned
    unalign_base = conf.align_mat_base
    unalign_tcp = np.linalg.inv(conf.align_mat_tcp)

    def robot_pose(serial, index):
        return unalign_base @ pose_to_mat(tcp_base[serial][index]["tcp"]) @ unalign_tcp

    def sensor_wrench(serial, index):
        rot = (robot_pose(serial, index) @ np.linalg.inv(conf.tcp2sensor_rot))[:3, :3]
        back = rot.T @ conf.align_mat_base[:3, :3].T
        raw = ft_base[serial][index]["raw"]
        return np.concatenate([back @ raw[:3], back @ raw[3:]])

    serials = [s for s in tcp_cam if s in scene.extrinsics and s in scene.intrinsics
               and len(tcp_cam[s]) == len(tcp_base.get(s, [])) > 5]
    first = [(s, i) for s in serials for i in range(3)]
    has_sensor = conf.sensor != "none"
    if has_sensor:
        low, high = conf.robot_tcp_field
        conf.update_offset([sensor_wrench(s, i) for s, i in first],
                           [raw_tcp_vector(robot_pose(s, i), conf)[low:high] for s, i in first])
    err = {"mm": [], "deg": [], "N": [], "calib_mm": []}
    for serial in serials:
        online = online_class(scene.calib_folder, conf, serial)
        # The same chain, but with the calibration pose the scene loader uses.
        cam_from_base = scene.extrinsics_base_aligned[serial]
        for i in range(0, len(tcp_cam[serial]), 5):
            record = raw_tcp_vector(robot_pose(serial, i), conf)
            pose, _ = online.project_raw_from_robot_sensor(record)
            truth = pose_to_mat(tcp_cam[serial][i]["tcp"])
            mine = pose_to_mat(pose)
            err["mm"].append(1000 * np.linalg.norm(mine[:3, 3] - truth[:3, 3]))
            err["deg"].append(angle_deg(mine[:3, :3], truth[:3, :3]))
            loader = cam_from_base @ pose_to_mat(tcp_base[serial][i]["tcp"])
            err["calib_mm"].append(1000 * np.linalg.norm(loader[:3, 3] - truth[:3, 3]))
            if has_sensor:
                wrench = online.project_raw_from_external_sensor(sensor_wrench(serial, i), record)
                err["N"].append(np.linalg.norm(wrench[:3] - ft_cam[serial][i]["zeroed"][:3]))
    return {k: float(np.median(v)) if v else None for k, v in err.items()}


def swap_ac(mat):
    """KUKA orientation with the A and C angles exchanged (issue 33 / pull request 34)."""
    from transforms3d.euler import euler2mat, mat2euler
    a, b, c = mat2euler(mat[:3, :3])
    out = mat.copy()
    out[:3, :3] = euler2mat(c, b, a)
    return out


def check_kinematics(scene, conf, chain):
    """C4: joints -> URDF -> one constant tool transform, against the recorded TCP."""
    end_link = END_LINK[conf.robot]
    joints, poses = [], []
    for serial, records in scene.tcp_base_aligned.items():
        table = scene.joint_angles_aligned.get(serial, {})
        for record in records:
            if record["timestamp"] in table:
                low, high = conf.robot_joint_field
                joints.append(table[record["timestamp"]][low:high])
                poses.append(pose_to_mat(record["tcp"]))
    flange = [chain.forward_kinematics(dict(zip(conf.robot_joint_sequence, q)))[end_link].matrix()
              for q in joints]

    def residual(targets):
        tools = [np.linalg.inv(f) @ t for f, t in zip(flange, targets)]
        shift = np.median([t[:3, 3] for t in tools], axis=0)
        turn = mean_rotation([t[:3, :3] for t in tools])
        return (float(np.median([1000 * np.linalg.norm(t[:3, 3] - shift) for t in tools])),
                float(np.median([angle_deg(t[:3, :3], turn) for t in tools])))

    out = dict(zip(("mm", "deg"), residual(poses)), samples=len(poses))
    if conf.robot == "kuka":
        fixed = [conf.align_mat_base @ p @ np.linalg.inv(conf.align_mat_tcp) for p in poses]
        fixed = [np.linalg.inv(conf.align_mat_base) @ swap_ac(p) @ conf.align_mat_tcp for p in fixed]
        out["swapped_mm"], out["swapped_deg"] = residual(fixed)
    return out


END_LINK = {}


def main():
    confs = {c.conf_num: c for c in load_conf(os.path.join(REPO, "configs", "configs.json"))}
    cfgs = [c for c in range(1, 8) if os.path.isdir(os.path.join(DATA, "calib", f"RH20T_cfg{c}"))
            and os.path.isdir(os.path.join(DATA, "lowdim", f"RH20T_cfg{c}"))]
    results = {}
    with tempfile.TemporaryDirectory() as work:
        for cfg in cfgs:
            conf = confs[cfg]
            with open(os.path.join(REPO, conf.robot_urdf), "rb") as urdf:
                chain = kinpy.build_chain_from_urdf(urdf.read())
            END_LINK[conf.robot] = last_link(chain, conf.robot_joint_sequence[-1])
            for path in scenes("lowdim", cfg):
                name = os.path.basename(path)
                if not complete(path, cfg):
                    continue
                folder = adapt_new_release(cfg, name, work)
                convert_scene(folder, folder, None, (320, 180))
                entry = {}
                dof = conf.robot_joint_field[1] - conf.robot_joint_field[0]

                def load(where=folder):
                    return RH20TScene(where, [confs[c] for c in sorted(confs)])

                for key, check in (
                        ("C1", lambda s: check_loader(load, dof)),
                        ("C1_one_loader", lambda s: check_loader(load, dof, shared=True)),
                        ("C2", lambda s: check_rates(s, path, cfg)),
                        ("C3", lambda s: check_processing(s, conf)),
                        ("C3_fixed", lambda s: check_processing(s, conf, FixedOnline)),
                        ("C4", lambda s: check_kinematics(s, conf, chain))):
                    try:
                        entry[key] = check(load())
                    except Exception as error:  # noqa: BLE001 - one bad scene must not end the run
                        entry[key] = {"error": f"{type(error).__name__}: {error}"}
                results[name] = entry
                print(f"[check] {name} {json.dumps(entry)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "check_data.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=1)
    return 0 if results else 1


def last_link(chain, joint_name):
    """Name of the link moved by the last joint."""
    stack = [chain._root]
    while stack:
        frame = stack.pop()
        if frame.joint.name == joint_name:
            return frame.link.name
        stack.extend(frame.children)
    raise KeyError(joint_name)


if __name__ == "__main__":
    sys.exit(main())
