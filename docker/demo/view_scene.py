"""Play a scene with visualize.py, with two faults repaired in memory.

1. Issue 17. RH20TScene keeps one merged time index for all base-frame getters. The first getter
called fills either the index used by the joint/gripper getters or the one used by the
pose/force getters; the other stays None and fails. This fills both.
2. get_trans_mat divides by the z component of a displacement, so the viewer stops when
the gripper moves exactly horizontally. Such a displacement gets 1 um in z here.
usage: view_scene.py --scene_folder S --cache_folder C, from a folder that holds visualize.py
"""
import argparse
import os
import sys

import yaml

from rh20t_api.scene import RH20TScene


def with_own_index(getter, loaders):
    """Give each family of getters its own time index."""
    key = "_index_" + loaders[0]
    fields = ("_base_aligned_timestamps", "_base_aligned_timestamps_in_serial",
              "_base_aligned_timestamps_time_serial_pairs")

    def wrapped(self, *args, **kwargs):
        kept = [getattr(self, f) for f in fields]
        if key not in self.__dict__:
            for field in fields:
                setattr(self, field, None)
            for loader in loaders:
                getattr(self, loader)()
            self.__dict__[key] = [getattr(self, f) for f in fields]
        for field, value in zip(fields, self.__dict__[key]):
            setattr(self, field, value)
        try:
            return getter(self, *args, **kwargs)
        finally:
            for field, value in zip(fields, kept):
                setattr(self, field, value)
    return wrapped


RH20TScene.get_joint_angles_aligned = with_own_index(RH20TScene.get_joint_angles_aligned, ["_load_joint_angles_aligned"])
RH20TScene.get_gripper = with_own_index(RH20TScene.get_gripper, ["_load_gripper"])
RH20TScene.get_tcp_aligned = with_own_index(RH20TScene.get_tcp_aligned, ["_load_tcp_base_aligned"])
RH20TScene.get_ft_aligned = with_own_index(RH20TScene.get_ft_aligned, ["_load_ft_base_aligned"])



def tolerant(get_trans_mat):
    def wrapped(start, end):
        if abs(end[2] - start[2]) < 1e-9:
            end = end.copy()
            end[2] += 1e-6
        return get_trans_mat(start, end)
    return wrapped


def main():
    sys.path.insert(0, os.getcwd())
    import visualize
    from utils.logger import logger_begin

    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_folder", required=True)
    parser.add_argument("--cache_folder", required=True)
    args = parser.parse_args()
    visualize.get_trans_mat = tolerant(visualize.get_trans_mat)
    with open(os.path.join("configs", "default.yaml"), encoding="utf-8") as handle:
        config = yaml.load(handle, Loader=yaml.FullLoader)
    logger = logger_begin(name="Vis Logger", color=True, level="DEBUG")
    visualize.visualize(args.scene_folder, args.cache_folder, config, logger)


if __name__ == "__main__":
    main()
