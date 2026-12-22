"""Check C5: extract one 640x360 scene, build its point clouds with visualize.py and
measure how well the clouds of the fixed cameras agree.

usage: check_cloud.py <work dir> <cfg> <scene> <time interval in ms>
Leaves <work>/scene_dir.txt, the extracted scene and <work>/cache for the viewer.
"""
import itertools
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import open3d as o3d
import yaml
from scipy.spatial import cKDTree

from common import DATA, OUT, REPO, link
from rh20t_api.configurations import load_conf
from rh20t_api.extract import convert_scene
from rh20t_api.scene import RH20TScene
from utils.logger import logger_begin
from utils.point_cloud import create_point_cloud_manager

LOW, HIGH = [-0.15, -0.5, -0.1], [0.9, 0.5, 0.9]  # bounding box of visualize.py


def prepare(work, cfg, name, interval):
    """Extract the videos; give visualize.py a folder with its own copy of default.yaml."""
    top = os.path.join(work, f"RH20T_cfg{cfg}")
    dest = os.path.join(top, name)
    source = os.path.join(DATA, "rgb640", f"RH20T_cfg{cfg}")
    link(os.path.join(source, "calib"), os.path.join(top, "calib"))
    for item in ("transformed", "metadata.json", "audio_mixed"):
        link(os.path.join(source, name, item), os.path.join(dest, item))
    for cam in os.listdir(os.path.join(source, name)):
        # Some camera folders have no color.mp4 (issue 14); extract.py stops at the first one.
        if cam.startswith("cam_") and os.path.exists(os.path.join(source, name, cam, "color.mp4")):
            for item in ("color.mp4", "timestamps.npy"):
                link(os.path.join(source, name, cam, item), os.path.join(dest, cam, item))
    convert_scene(dest, dest, os.path.join(DATA, "depth640", f"RH20T_cfg{cfg}", name), (640, 360))
    run = os.path.join(work, "run")
    for item in ("models", "visualize.py", "rh20t_api", "utils", os.path.join("configs", "configs.json")):
        link(os.path.join(REPO, item), os.path.join(run, item))
    with open(os.path.join(REPO, "configs", "default.yaml"), encoding="utf-8") as handle:
        text = handle.read()
    with open(os.path.join(run, "configs", "default.yaml"), "w", encoding="utf-8") as handle:
        handle.write(text.replace("time_interval: 100", f"time_interval: {interval}"))
    with open(os.path.join(work, "scene_dir.txt"), "w", encoding="utf-8") as handle:
        handle.write(dest)
    return dest, run


def camera_clouds(scene, manager, stamp):
    clouds = {}
    for serial, pair in scene.get_image_path_pairs(stamp).items():
        if serial in scene.in_hand_serials or not pair or not os.path.exists(pair[1]):
            continue
        cloud = manager.rgbd_to_pointcloud(serial[0].isalpha(), pair[0], pair[1], 640, 360,
                                           scene.intrinsics[serial], scene.extrinsics_base_aligned[serial])
        cloud = manager.filter_pointclouds([cloud.voxel_down_sample(manager.downsample_voxel_size_m)],
                                           10, 2.0, 0.01)[0]
        cloud = cloud.crop(o3d.geometry.AxisAlignedBoundingBox(LOW, HIGH))
        if len(cloud.points) > 500:
            clouds[serial] = np.asarray(cloud.points)
    return clouds


def pair_distances(clouds, shift=0.0):
    out = {}
    for (name_a, a), (name_b, b) in itertools.combinations(clouds.items(), 2):
        moved = b + np.array([shift, shift, shift]) / np.sqrt(3)
        distance = np.concatenate([cKDTree(a).query(moved)[0], cKDTree(moved).query(a)[0]])
        out[f"{name_a}-{name_b}"] = float(1000 * np.median(distance))
    return out


def overlap_error(scene, stamp):
    """Added after the first run: compare only surfaces that both cameras of a pair see.

    Every depth pixel of camera A inside the box is projected into camera B; the depth B
    measured there is compared with the projected one. Differences above 100 mm count as
    occlusion and are left out, so the share of pixels kept is reported too.
    """
    views = {}
    for serial, pair in scene.get_image_path_pairs(stamp).items():
        if serial in scene.in_hand_serials or not pair or not os.path.exists(pair[1]):
            continue
        depth = cv2.imread(pair[1], cv2.IMREAD_UNCHANGED).astype(np.float64)
        depth /= 4000.0 if serial[0].isalpha() else 1000.0
        depth[(depth < 0.4) | (depth > 1.0)] = 0
        intrinsic = 0.5 * scene.intrinsics[serial][:3, :3]
        intrinsic[2, 2] = 1
        views[serial] = (depth, intrinsic, scene.extrinsics_base_aligned[serial])
    out = {}
    for (name_a, (depth_a, k_a, e_a)), (name_b, (depth_b, k_b, e_b)) in itertools.permutations(views.items(), 2):
        v, u = np.nonzero(depth_a)
        rays = np.linalg.inv(k_a) @ np.stack([u, v, np.ones_like(u)]).astype(np.float64)
        base = np.linalg.inv(e_a) @ np.vstack([rays * depth_a[v, u], np.ones(len(u))])
        inside = np.all((base[:3].T > LOW) & (base[:3].T < HIGH), axis=1)
        seen = (e_b @ base[:, inside])[:3]
        pixel = k_b @ seen
        col, row = np.round(pixel[:2] / pixel[2]).astype(int)
        valid = (seen[2] > 0) & (col >= 0) & (col < depth_b.shape[1]) & (row >= 0) & (row < depth_b.shape[0])
        measured = depth_b[row[valid], col[valid]]
        gap = np.abs(measured - seen[2][valid])[measured > 0] * 1000
        if len(gap) > 2000:
            near = gap[gap < 100]
            out[f"{name_a}>{name_b}"] = (float(np.median(near)) if len(near) else 100.0, float(len(near) / len(gap)))
    return out


def main():
    work, cfg, name, interval = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    dest, run = prepare(work, cfg, name, interval)
    cache = os.path.join(work, "cache")
    subprocess.run([sys.executable, "visualize.py", "--scene_folder", dest, "--cache_folder", cache,
                    "--preprocess"], cwd=run, check=True)
    sizes = [len(o3d.io.read_point_cloud(os.path.join(cache, f)).points) for f in sorted(os.listdir(cache))]
    scene = RH20TScene(dest, load_conf(os.path.join(REPO, "configs", "configs.json")))
    with open(os.path.join(run, "configs", "default.yaml"), encoding="utf-8") as handle:
        config = yaml.load(handle, Loader=yaml.FullLoader)
    manager = create_point_cloud_manager(logger_begin(name="cloud", color=False, level="INFO"), config)
    middle = (scene.start_timestamp + scene.end_timestamp) // 2
    clouds = camera_clouds(scene, manager, middle)
    pairs = pair_distances(clouds)
    result = {"scene": name, "clouds_written": len(sizes), "median_points": float(np.median(sizes)),
              "cameras": len(clouds), "pairs_mm": pairs, "median_mm": float(np.median(list(pairs.values()))),
              "worst_mm": max(pairs.values()),
              "control_shift_50mm": float(np.median(list(pair_distances(clouds, 0.05).values())))}
    overlap = overlap_error(scene, middle)
    result["overlap_pairs"] = overlap
    result["overlap_median_mm"] = float(np.median([v[0] for v in overlap.values()]))
    result["overlap_kept_share"] = float(np.median([v[1] for v in overlap.values()]))
    result["calib_quality"] = scene.metadata["calib_quality"]
    print(f"[cloud] {json.dumps(result)}")
    with open(os.path.join(OUT, f"check_cloud_cfg{cfg}.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)


if __name__ == "__main__":
    main()
