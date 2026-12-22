"""Fetch a small sample of RH20T without an account.

The official archives are .tar.gz files of 15 MB to 570 GB. A gzip stream can be
decoded from its first byte, so this script reads only the beginning of an archive
and keeps the robot scenes it finds there.

Not saved: human demonstrations (`*_human`, they may show faces) and the
calibration photographs (`calib/*/imgs`).

usage: fetch_sample.py <source> <cfg> <megabytes> <destination>
  source: calib | lowdim | color   320x180 release, authors' Hugging Face page
          rgb640 | depth640        640x360 release, authors' Google Drive
Every download goes to <destination>/<source>/RH20T_cfg<N>/...
Exit status 1, with a message, when the server refuses the archive (Google Drive often
reports "quota exceeded" for these files).
"""
import os
import sys
import tarfile

import requests

HF = "https://huggingface.co/datasets/tonyfanggalaxies/RH20T/resolve/main"
DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
# Links of https://rh20t.github.io/#download
RGB640 = {
    1: "1xbFMNQDYZKMf_jL4f6e06iT95BZQe4eG", 2: "1dCRwmdn3cg2330zhY0lIPvG6Q9YGoCYz",
    3: "1uwieq-EbA_eTXE668ekypQV1cO9PDfES", 4: "1fmVJMyiiKw8qOemU5FPzsW1NT3f5Kyjx",
    5: "17QgZ2HNdOAzF4krJ4eegH1rWnUTXfWDm", 6: "1Ytio7KTeU4gFlZNzl0-oX8wG-57VAbE9",
    7: "1ddwXNcRV3oi2mpMTLyhDvttwdd0lGRgX",
}
DEPTH640 = {
    1: "1RcglSD0_S10xsIwQVmJhC0flAQ9WZtIM", 2: "1Z-g-A7Smlxi4AI6h9nJ04bcdHmGiSWQK",
    3: "1aekLEcX1ruS9f2z6900ys5t_U_OJnEzQ", 4: "1cPuQ9LV_Kn2BEcr_a5AKd8or5xRvioYA",
    5: "1-TCrstA_FMuYqb9SbmFnos6f8kuzlkQM", 6: "1dFVSjah4LeH2Liy2hVuYuxjd-4vZ_n4H",
    7: "1o4nmbzkfw9EiWwP0Ri6E4Q75cgipZZhh",
}


def url_of(source, cfg):
    if source == "rgb640":
        return DRIVE.format(RGB640[cfg])
    if source == "depth640":
        return DRIVE.format(DEPTH640[cfg])
    return f"{HF}/RH20T_{source}/RH20T_cfg{cfg}.tar.gz"


def wanted(name):
    return "_human" not in name and "/imgs/" not in name and not name.endswith(".txt")


def safe_path(root, name):
    path = os.path.realpath(os.path.join(root, name))
    if not path.startswith(os.path.realpath(root) + os.sep):
        raise ValueError(f"unsafe member name {name}")
    return path


def open_archive(url, megabytes):
    reply = requests.get(url, headers={"Range": f"bytes=0-{int(megabytes * 1e6) - 1}"},
                         stream=True, timeout=60)
    if reply.status_code >= 400:
        return None, f"the server answered {reply.status_code} {reply.reason}"
    if "text/html" in reply.headers.get("content-type", ""):
        page = reply.raw.read(100_000, decode_content=True).decode("utf-8", "replace").lower()
        quota = "quota exceeded" in page or "too many users" in page
        return None, "Google Drive reports 'quota exceeded'" if quota else "the server sent a web page, not the archive"
    return reply, None


def fetch(source, cfg, megabytes, destination):
    root = os.path.join(destination, source)
    os.makedirs(root, exist_ok=True)
    reply, problem = open_archive(url_of(source, cfg), megabytes)
    if reply is None:
        sys.exit(f"[fetch] {source} cfg{cfg}: nothing downloaded, {problem}")
    saved, partial = 0, None
    try:
        with tarfile.open(fileobj=reply.raw, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile() or not wanted(member.name):
                    continue
                partial = safe_path(root, member.name)
                os.makedirs(os.path.dirname(partial), exist_ok=True)
                with archive.extractfile(member) as src, open(partial, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
                partial = None
                saved += 1
    except (tarfile.ReadError, EOFError, OSError) as error:
        print(f"[fetch] stopped at the end of the requested part ({error})")
    if partial and os.path.exists(partial):
        os.remove(partial)
    print(f"[fetch] {source} cfg{cfg}: {saved} files from the first {megabytes:g} MB")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    fetch(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
