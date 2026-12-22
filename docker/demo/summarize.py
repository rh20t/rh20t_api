"""Print the verdict of every criterion from check_data.json, check_cloud.json, check_view.json."""
import json
import os
import sys

import numpy as np

from common import OUT


def load(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def med(entries, check, key):
    values = [e[check][key] for e in entries if isinstance(e[check], dict) and e[check].get(key) is not None]
    return float(np.median(values)) if values else None


def near(value, target):
    return value is not None and abs(value - target) <= 0.1 * target


def show(value):
    return "n/a" if value is None else f"{value:.3g}" if value < 1000 else f"{value:.0f}"


def main():
    groups = {}
    for name, entry in load("check_data.json").items():
        groups.setdefault(int(name[-1]), []).append(entry)
    verdict = {c: bool(groups) for c in ("C1", "C2", "C3", "C4")}
    for cfg, entries in sorted(groups.items()):
        c1 = any(e["C1"] == [] for e in entries)
        shared = any(e["C1_one_loader"] == [] for e in entries)
        cam, joint, fast = (med(entries, "C2", k) for k in ("camera_hz", "joint_hz", "ft_tcp_hz"))
        c2 = near(cam, 10) and near(joint, 10) and near(fast, 100)
        touch = ""
        if cfg == 7:
            hertz = med(entries, "C2", "tactile_hz")
            c2 = c2 and near(hertz, 200) and med(entries, "C2", "tactile_values") == 96
            touch = f" tactile {show(hertz)} Hz"
        mm, deg, newton = (med(entries, "C3", k) for k in ("mm", "deg", "N"))
        c3 = mm is not None and mm <= 1 and deg <= 0.1 and (newton is None or newton <= 0.1)
        fmm, fdeg = med(entries, "C3_fixed", "mm"), med(entries, "C3_fixed", "deg")
        kmm, kdeg = med(entries, "C4", "mm"), med(entries, "C4", "deg")
        c4 = kmm is not None and kmm <= 5 and kdeg <= 1
        swap = med(entries, "C4", "swapped_deg")
        words = {True: "ok", False: "FAIL"}
        print(f"[demo] cfg{cfg} {len(entries)} scenes | C1 {words[c1]} (one shared loader: {words[shared]})"
              f" | C2 {words[bool(c2)]} camera {show(cam)} (mean {show(med(entries, 'C2', 'camera_mean_hz'))})"
              f" joint {show(joint)} F/T+TCP {show(fast)} (mean {show(med(entries, 'C2', 'ft_tcp_mean_hz'))}) Hz{touch}"
              f" | C3 {words[c3]} {show(mm)} mm {show(deg)} deg {show(newton)} N, repaired {show(fmm)} mm {show(fdeg)} deg"
              f" | C4 {words[c4]} {show(kmm)} mm {show(kdeg)} deg"
              + (f", A/C swapped {show(swap)} deg" if swap is not None else ""))
        for key, value in zip(("C1", "C2", "C3", "C4"), (c1, c2, c3, c4)):
            verdict[key] = verdict[key] and bool(value)
    clouds = {c: load(f"check_cloud_cfg{c}.json") for c in (5, 7)}
    clouds = {c: cloud for c, cloud in clouds.items() if cloud}
    view = load("check_view.json")
    verdict["C5"] = bool(clouds) and all(c["median_mm"] <= 10 for c in clouds.values())
    for cfg, cloud in clouds.items():
        print(f"[demo] cfg{cfg} C5 {'ok' if cloud['median_mm'] <= 10 else 'FAIL'} {cloud['clouds_written']} clouds,"
              f" {cloud['cameras']} fixed cameras, median pair distance {cloud['median_mm']:.1f} mm"
              f" (50 mm shift: {cloud['control_shift_50mm']:.1f}); where both cameras see the surface"
              f" {cloud['overlap_median_mm']:.1f} mm ({100 * cloud['overlap_kept_share']:.0f} % of pixels),"
              f" calib_quality {cloud['calib_quality']}")
    verdict["C6"] = bool(view) and view["upstream_ok"]
    if view:
        print(f"[demo] C6 upstream viewer: {view['upstream']}; with two repairs: {view['repaired']}")
    words = {k: "PASS" if v else "FAIL" for k, v in verdict.items()}
    if not clouds:
        words["C5"] = "NOT RUN"
    if not view:
        words["C6"] = "NOT RUN"
    failed = [k for k, v in verdict.items() if not v]
    print("[demo] criteria: " + ", ".join(f"{k} {v}" for k, v in words.items()))
    print(f"[demo] RESULT: {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
