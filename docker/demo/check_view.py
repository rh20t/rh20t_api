"""Check C6: play the scene with visualize.py on the current X display, first as published,
then through view_scene.py, and save a screenshot with the viewer's own keys (Alt, then C).

usage: check_view.py <work dir>   (after check_cloud.py)
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

from common import OUT, REPO


def play(script, work, log_name, screenshot):
    run = os.path.join(work, "run")
    with open(os.path.join(work, "scene_dir.txt"), encoding="utf-8") as handle:
        scene = handle.read()
    log_path = os.path.join(OUT, log_name)
    with open(log_path, "w", encoding="utf-8") as log:
        viewer = subprocess.Popen([sys.executable, script, "--scene_folder", scene, "--cache_folder",
                                   os.path.join(work, "cache")], cwd=run, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT)
        if screenshot:
            for _ in range(240):  # wait until playback starts
                with open(log_path, encoding="utf-8") as so_far:
                    if "Chosen camera" in so_far.read() or viewer.poll() is not None:
                        break
                time.sleep(0.5)
            time.sleep(1.5)
            for key, wait in (("Alt_L", 3), ("c", 6), ("Alt_L", 1)):
                if viewer.poll() is None:
                    subprocess.run(["xdotool", "key", key], check=False)
                    time.sleep(wait)
        # The keyboard thread of the viewer ends only at the next key press, so without one
        # the process stays alive after its last line.
        waited = 0
        while viewer.poll() is None and waited < 1500:
            time.sleep(2)
            waited += 2
            with open(log_path, encoding="utf-8") as so_far:
                if re.search(r"Average FPS|ZeroDivisionError", so_far.read()):
                    subprocess.run(["xdotool", "key", "a"], check=False)
    with open(log_path, encoding="utf-8") as log:
        text = log.read()
    fps = re.search(r"Average FPS: ([\d.]+)", text)
    errors = re.findall(r"^(\w*Error: .*)$", text, flags=re.M)
    clean = fps is not None and not errors
    return clean, f"played to the end, {fps.group(1)} FPS" if clean else (errors or ["no FPS line"])[0]


def main():
    work = sys.argv[1]
    upstream_ok, upstream = play("visualize.py", work, "view_upstream.log", False)
    repaired_ok, repaired = play(os.path.join(REPO, "docker", "demo", "view_scene.py"), work,
                                 "view_repaired.log", True)
    shots = sorted(glob.glob(os.path.join(work, "run", "res", "*", "task_*.png")))
    if shots:
        shutil.copy(shots[-1], os.path.join(OUT, "viewer.png"))
        repaired += ", screenshot viewer.png"
    result = {"upstream_ok": upstream_ok, "upstream": upstream, "repaired_ok": repaired_ok, "repaired": repaired}
    print(f"[view] {json.dumps(result)}")
    with open(os.path.join(OUT, "check_view.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)


if __name__ == "__main__":
    main()
