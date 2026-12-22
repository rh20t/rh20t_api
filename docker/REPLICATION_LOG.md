---
venue: ICRA
year: 2024
repo: rh20t__rh20t_api
url: https://github.com/rh20t/rh20t_api
commit: aa31244
paper: "RH20T: A Comprehensive Robotic Dataset for Learning Diverse Skills in One-Shot"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/demo/ (fetch_data.sh, fetch_sample.py, run_demo.sh, common.py, check_data.py, check_cloud.py, check_view.py, view_scene.py, summarize.py), docker/patches/ (three proposed fixes, not applied)
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "downloaded without an account, about 4.4 GB of transfer in total (first MB of the authors' archives on Hugging Face and Google Drive, one RGB part from an unofficial copy, see Chronology 2); 2.1 GB kept"
demo: "Loads 44 robot scenes of all 7 configurations with the API, compares rates with Table III, recomputes the camera-frame poses and forces, checks forward kinematics, builds point clouds of two scenes and plays one in the viewer"
run_command: "docker build -t rh20t_api:demo . && docker run --rm -v $PWD/data:/data rh20t_api:demo docker/demo/fetch_data.sh && docker run --rm -v $PWD/data:/data:ro -v $PWD/out:/out rh20t_api:demo"
result: partial
result_detail: "Demo prints FAIL against the criterion fixed beforehand (1 of 6 parts pass). Loader works on scenes of all 7 configurations (every getter in 42 of 44 scenes); recomputed camera-frame poses equal the released ones for Cfg 1-4 (0 mm), but RH20TOnline is wrong for Franka (median 211 mm, 180 deg) and KUKA (614 m, millimetres not converted); joints and TCP agree for Flexiv, UR5 and Franka (<= 1.4 mm, <= 0.27 deg), not for KUKA (3-4 deg, 0.005 deg after exchanging A and C); rates differ from Table III (cameras 8.4-14.5 Hz, tactile 98.5 instead of 200 Hz); visualize.py stops at its first frame as published and plays to the end with two repairs. The paper's ACT results (Tables IV, V) need training and a real robot: not tested"
fixes: "Headless run under Xvfb (pynput needs X even for --preprocess); August 2023 package versions pinned; adapter for the folder layout and time-stamp format of the 320x180 release; camera folders without color.mp4 left out; in-memory repairs for issue 17 (shared time index) and for a division by zero in get_trans_mat; key press sent so that the viewer process ends"
image_size: 3.64 GB
build_minutes: 7
work_minutes: 70
date: "2026-12-22"
---

## Summary

This repository is the Python API and Open3D viewer of the RH20T dataset. It holds no training code, so the paper's policy results (ACT, Tables IV and V) are outside it; they also need network training and a real Flexiv robot. What can be tested is the paper's description of the data (Tables II and III, "Processing", Fig. 6) and the API itself, on the authors' own data.

The data can be sampled without an account: the archives are gzip streams, so their first MB already contain complete scenes. 44 robot scenes covering all seven configurations were used. The API loads them and its frame conversion reproduces the released files for four configurations. The checks also found faults: two were already reported (issues 17 and 33) and are confirmed here, and at least two do not appear in the issues (`RH20TOnline` for Franka and KUKA, a division by zero in the viewer).

The result is `partial`: only part of the paper is covered, and five of the six parts of the criterion fail.

## Repository

- `rh20t_api/`: `extract.py` (video to images), `scene.py` (`RH20TScene`), `online.py` (`RH20TOnline`), `configurations.py`.
- `visualize.py` and `utils/`: point clouds and playback. `configs/configs.json`: the seven robot configurations. `models/`: URDF and meshes.
- No tests, no sample data. `scripts/test_joint_angle_getter.py` has the authors' paths built in.

## Steps

- C1 loader: for at least one scene of every configuration tested, every data getter of the README returns finite values of the documented shape.
- C2 Table III: per configuration, the median camera and joint rate is 10 Hz +-10 %, the TCP and force/torque rate 100 Hz +-10 %, joints have 6/7 values, force/torque 6; in Cfg 7 the tactile data has 2x16x3 values at 200 Hz +-10 %.
- C3 processing: TCP poses and forces recomputed with the repository's functions (RH20TOnline) from base-frame data, calibration and configs.json agree with the released camera-frame files: median <= 1 mm, <= 0.1 deg, <= 0.1 N, for every configuration.
- C4 calibrated and synchronised (Fig. 6): forward kinematics of the recorded joints agrees with the recorded TCP up to one constant transform per scene: median residual <= 5 mm and <= 1 deg, for every robot. (Issue 33 reports that KUKA fails this; the criterion is not relaxed for it.)
- C5 point cloud (Fig. 6): in the cloud made by `visualize.py --preprocess`, median nearest-neighbour distance between fixed cameras <= 10 mm.
- C6 viewer: `visualize.py` plays a scene to its end under a virtual display and a screenshot shows the robot model.
- PASS only if all six hold for all configurations tested.

The criterion above was not changed after it was written. Two diagnostics were added later and do not count for the verdict: C5 "where both cameras see the surface", and the "repaired" columns of C3 and C6.

### Chronology

1. **Issues.** All 29 issues, open and closed, and the 5 pull requests were read. Relevant: 17 (viewer `TypeError`), 14 (camera folders without `color.mp4`), 29 (new 320x180 release), 33 and pull request 34 (KUKA orientation), 4 (Google Drive quota).
2. **Data.** The authors' Hugging Face page `tonyfanggalaxies/RH20T` is open (no account, no agreement) and has color, low-dimensional and calibration archives at 320x180. Google Drive accepts partial requests for the 640x360 release. `fetch_sample.py` reads the first MB of each archive. Drive answered "quota exceeded" for the Cfg 5 RGB archive, so our run took that one part from an unofficial copy on Hugging Face, which was not compared with the original. The script in this branch uses only the authors' links; when Drive refuses, it says so and continues. Later the Cfg 7 depth archive gave the same answer, and in a last test all four 640x360 archives did.
3. **Privacy.** The authors ask users not to inspect footage of volunteers. Human demonstrations and calibration photographs are not saved, and no image from the dataset is published here.
4. **Build.** Python 3.10 with versions of August 2023. No problem.
5. **New release format.** `extract.py` failed on the 320x180 release: `ValueError: can only convert an array of size 1 to a Python scalar`. In that release `timestamps.npy` is a plain array (the code expects a dictionary) and lies in `cam_*/color/`. `common.py` rearranges each scene; no upstream file is changed.
6. **`--preprocess` without a display** failed: `ImportError: this platform is not supported: ('failed to acquire X connection ...')`, from `pynput`. All viewer steps run under Xvfb.
7. **Cfg 5, 640x360:** `extract.py:70` stopped at `assert os.path.exists(color_file)`, because one camera folder has no `color.mp4`. In `convert_rh20t` the same error is lost, since the results of `apply_async` are never read, and the cameras after that folder are not converted. A test with five synthetic cameras, one of them without `color.mp4`, confirmed it: `convert_rh20t` returned without a message and only the camera listed before that one was converted. This may explain issues 14 and 15 (not confirmed). The folder is left out here.
8. **Viewer as published:** `TypeError: 'NoneType' object is not subscriptable` in `scene.py:576`, at the first frame. The process then stays alive until a key is pressed, because the keyboard thread waits for one.
9. **Viewer with issue 17 repaired:** played to the end at a 500 ms step, but at the upstream step of 100 ms it stopped at the second frame with `ZeroDivisionError` in `get_trans_mat` (`visualize.py:47`), which divides by the vertical component of a displacement and so fails for an exactly horizontal movement. With a 1 um offset in that case, the scene plays to the end at both steps.

## Result

Medians over the scenes of each configuration (`run_c/check_data.json`). Three complete runs (`run_a`, `run_b`, `run_c`) gave identical values for C1-C4.

| Cfg | Robot | Scenes | Camera rate, Hz (paper 10) | F/T and TCP rate, Hz (paper 100) | `RH20TOnline` against released poses | Same, calibration pose converted | Joints against TCP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Flexiv | 4 | 10.4 | 100 | 0 mm, 0 deg | 0 mm | 1.39 mm, 0.049 deg |
| 2 | Flexiv | 5 | 13.9 | 125 | 0 mm, 0 deg | 0 mm | 0.69 mm, < 0.001 deg |
| 3 | UR5 | 7 | 8.4 | 125 | 0 mm, 0 deg | 0 mm | 0.46 mm, 0.135 deg |
| 4 | UR5 | 6 | 8.7 | 125 | 0 mm, 0 deg | 0 mm | 0.46 mm, 0.125 deg |
| 5 | Franka | 9 | 14.5 | not in these scenes | **211 mm, 180 deg** | 0 mm | 0.03 mm, 0.269 deg |
| 6 | KUKA | 6 | 11.8 | 125 | **614 m**, 0 deg | 0 mm | 2.33 mm, **2.98 deg** |
| 7 | KUKA | 7 | 11.0 | 125 | **614 m**, 0 deg | 0 mm | 3.12 mm, **4.06 deg** |

| Criterion | Verdict | Observed |
| --- | --- | --- |
| C1 loader | PASS | The eight pose, force, joint and gripper getters, image paths, audio path, intrinsics and extrinsics work on scenes of all 7 configurations, with one `RH20TScene` per getter. 42 of the 44 scenes pass every getter; in one Cfg 3 scene two cameras have empty force records, and one Cfg 5 scene has no calibration of the in-hand camera. With one object for all getters it fails in every configuration (issue 17) |
| C2 Table III | FAIL | Only Cfg 1 is within 10 %. Sizes agree (6/7 joints, 6 force values, 2x16x3 tactile). Tactile data arrives at 98.5 Hz, the paper says 200 Hz |
| C3 processing | FAIL | Exact for Cfg 1-4; wrong for Franka and KUKA (below). Forces within 0.06 N wherever there is a sensor |
| C4 kinematics | FAIL | Flexiv, UR5 and Franka pass; KUKA fails |
| C5 point cloud | FAIL | Median distance between cameras 50.8 mm (Cfg 5) and 78.5 mm (Cfg 7), limit 10 mm |
| C6 viewer | FAIL | Stops at the first frame as published; plays to the end at about 9 frames/s with two repairs |

**`RH20TOnline` (not in the issues).** `online.py` loads `calib/*/tcp.npy` and passes it on without the robot's converter, while `RH20TScene` uses `tcp_preprocessor`. For KUKA the position stays in millimetres; for Franka a rotation vector is read as Euler angles. Applying `calib_tcp_preprocessors`, which `configurations.py` defines and stores in each `Configuration` but nothing calls, brings the error to 0 mm for the three configurations.

**KUKA orientation (issue 33).** After exchanging the angles A and C, joints and recorded orientation agree to 0.003 deg (Cfg 7) and 0.005 deg (Cfg 6). The issue checked Cfg 7 and only suspected Cfg 6; both are affected.

**Pull request 34 on real data (added later).** The raw KUKA angles were rebuilt from the released base-frame poses and passed through the preprocessor of pull request 34 (13 scenes, every fifth sample). The disagreement with the joints falls from 3.06 to 0.005 deg (Cfg 6) and from 4.05 to 0.003 deg (Cfg 7), medians over scenes. The function also converts the calibration pose, which was recorded by the same controller, so the exchange belongs there too; all seven calibration poses have A and C close to +-180 deg, and it turns them by only 0.21 to 0.22 deg. The released KUKA files were made with the old order: they match the API exactly without the exchange, and not with it. With it, `RH20TOnline` differs from the released camera-frame poses by a median of 4.0 deg and 0.4 mm (Cfg 6) and 3.1 deg and 0.3 mm (Cfg 7). So after that change the released KUKA poses need the same correction, or regeneration, before they are mixed with new API output.

**Proposed fixes (`docker/patches/`, added later).** `online_calib_pose.patch` (one line), `scene_time_index.patch` (issue 17, four lines: each family of getters checks its own index; the time stamps of the four files are the same in all 74 scene folders examined) and `viewer_horizontal_move.patch`. They are not applied in the image. With the three applied to a copy, the whole demo was run at 500 ms and at the upstream step of 100 ms: `RH20TOnline` gives 0 mm for all seven configurations, one shared `RH20TScene` serves all getters, and `visualize.py` plays the Cfg 7 scene to its end at both steps (C3 and C6 pass; the other criteria do not change).

**Point cloud.** The C5 distance also counts surfaces that only one camera of a pair sees, so it is a poor measure of calibration: a deliberate 50 mm shift only raises it to 66.7 and 83.9 mm. On surfaces that both cameras see, the depth difference is 11.5 mm (Cfg 5, calibration quality 2) and 19.1 mm (Cfg 7, quality -1), still above 10 mm. That figure leaves out differences over 100 mm as occlusion. The project page warns that depth in the 640x360 release suffers from video compression; its share was not measured.

```
[demo] cfg1 4 scenes | C1 ok (one shared loader: FAIL) | C2 ok camera 10.4 (mean 9.64) joint 10.4 F/T+TCP 100 (mean 90.3) Hz | C3 ok 0 mm 0 deg 4.04e-15 N, repaired 0 mm 0 deg | C4 ok 1.39 mm 0.049 deg
[demo] cfg2 5 scenes | C1 ok (one shared loader: FAIL) | C2 FAIL camera 13.9 (mean 13.2) joint 13.9 F/T+TCP 125 (mean 111) Hz | C3 ok 0 mm 0 deg 7.08e-15 N, repaired 0 mm 0 deg | C4 ok 0.691 mm 1.3e-05 deg
[demo] cfg3 7 scenes | C1 ok (one shared loader: FAIL) | C2 FAIL camera 8.39 (mean 7.88) joint 8.39 F/T+TCP 125 (mean 125) Hz | C3 ok 0 mm 0 deg 0.0114 N, repaired 0 mm 0 deg | C4 ok 0.463 mm 0.135 deg
[demo] cfg4 6 scenes | C1 ok (one shared loader: FAIL) | C2 FAIL camera 8.68 (mean 8.01) joint 8.68 F/T+TCP 125 (mean 125) Hz | C3 ok 0 mm 0 deg 2.69e-13 N, repaired 0 mm 0 deg | C4 ok 0.458 mm 0.125 deg
[demo] cfg5 9 scenes | C1 ok (one shared loader: FAIL) | C2 FAIL camera 14.5 (mean 13.8) joint 14.5 F/T+TCP n/a (mean n/a) Hz | C3 FAIL 211 mm 180 deg n/a N, repaired 0 mm 0 deg | C4 ok 0.0269 mm 0.269 deg
[demo] cfg6 6 scenes | C1 ok (one shared loader: FAIL) | C2 FAIL camera 11.8 (mean 11.6) joint 11.8 F/T+TCP 125 (mean 119) Hz | C3 FAIL 614051 mm 0 deg 0.0606 N, repaired 0 mm 0 deg | C4 FAIL 2.33 mm 2.98 deg, A/C swapped 0.00482 deg
[demo] cfg7 7 scenes | C1 ok (one shared loader: FAIL) | C2 FAIL camera 11 (mean 10.5) joint 11 F/T+TCP 125 (mean 125) Hz tactile 98.5 Hz | C3 FAIL 614039 mm 0 deg 0.0105 N, repaired 0 mm 0 deg | C4 FAIL 3.12 mm 4.06 deg, A/C swapped 0.00315 deg
[demo] cfg5 C5 FAIL 38 clouds, 6 fixed cameras, median pair distance 50.8 mm (50 mm shift: 66.7); where both cameras see the surface 11.5 mm (65 % of pixels), calib_quality 2
[demo] cfg7 C5 FAIL 26 clouds, 8 fixed cameras, median pair distance 78.5 mm (50 mm shift: 83.9); where both cameras see the surface 19.1 mm (72 % of pixels), calib_quality -1
[demo] C6 upstream viewer: TypeError: 'NoneType' object is not subscriptable; with two repairs: played to the end, 8.899 FPS, screenshot viewer.png
[demo] criteria: C1 PASS, C2 FAIL, C3 FAIL, C4 FAIL, C5 FAIL, C6 FAIL
[demo] RESULT: FAIL
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/rh20t__rh20t_api.git
cd rh20t__rh20t_api
docker build -t rh20t_api:demo .
mkdir -p data out && chmod a+w data out
docker run --rm -e CFGS="1 2 3 4 5 6 7" -v "$PWD/data:/data" rh20t_api:demo docker/demo/fetch_data.sh
docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/out:/out" rh20t_api:demo
```

Without `CFGS` only Cfg 3, 5 and 7 are fetched (about 1.7 GB instead of 4 GB). `-e INTERVAL=100` uses the upstream time step. The demo takes about 6 minutes and exits with status 1, because the criterion fails. If Google Drive refuses the 640x360 archives, C5 and C6 are skipped; try again later.

## Limitations / notes

- The sample is the start of each archive: one task, 1-2 volunteers per configuration. Rates and errors may differ elsewhere in the 110,000 sequences.
- The raw robot records are not in the release. For C3 they were rebuilt from the released base-frame poses, so C3 tests the conversion to the cameras, not the original recording.
- Table III lists 100 Hz data for all configurations; the Cfg 5 scenes used have an empty high-frequency file.
- Dataset totals (110,000 sequences, 147 tasks, 10:1 success ratio) were not checked: that needs all archives. Joint torque and infrared images of Table III were not found in the files used.
- One Cfg 5 scene could not be fully loaded: its calibration has no pose for the in-hand camera, so C3 covers 43 scenes.
- `fetch_data.sh` was not run from end to end, to stay under the transfer limit. `fetch_sample.py` was run for every source, in the container and on the host; the sizes set in `fetch_data.sh` for the 640x360 archives (220 MB) are close to those used (200 to 250 MB).
- Compared with the image of the runs above, this branch changes `fetch_sample.py` and `fetch_data.sh` (no unofficial copy, clear message on refusal), `run_demo.sh` (skips C5 when the RGB is missing too), `yaml.safe_load`, comments and `.dockerignore`. The image was rebuilt from this branch and the demo run once more on the full sample: `check_data.json` and both `check_cloud_cfg*.json` are byte-identical to those of `run_c`, and the viewer behaves the same. The new download script was tested with small downloads (under 0.1 GB) from the authors' Hugging Face page, and with Google Drive refusing all four 640x360 archives.
- After `run_c` the scripts changed only in how they handle missing depth archives; the final image was run once more without depth (`run_nodepth`): C1-C4 the same, C5 and C6 `NOT RUN`.
- CPU only, 3 CPUs. The host was shared: times and frame rates are indicative.
- No upstream file was changed.

## Reviewer note (2026-12-22)

- Checked in the source: `online.py` loads `calib/*/tcp.npy` without a converter, `calib_tcp_preprocessors` is defined in `configurations.py` and never called, and `RH20TScene._load_calib_tcp` does convert the same file. `get_trans_mat` divides by the vertical component (`visualize.py:47-48`).
- `check_data.json` is byte-identical in all four runs. The viewer's upstream time step stopped in `run_b` with the division by zero; the complete playback in `run_c` needs both repairs.
- The result stays `partial`. The API works on real scenes of every configuration, but the paper's own results (policy training, Tables IV and V) are not covered. Several of the six `FAIL`s say more about our limits than about the dataset: the 10 % margin on nominal rates, and the C5 distance, which also counts surfaces seen by one camera only.
- One archive part came from an unofficial copy on Hugging Face, because Google Drive had reached its quota. It was not compared with the original.
