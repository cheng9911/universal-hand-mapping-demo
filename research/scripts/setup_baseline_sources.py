#!/usr/bin/env python3
"""Fetch pinned baseline code and register it in the active conda environment.

Only public source code is downloaded. No data, models, or weights are fetched.
Existing source changes are preserved; an unexpected commit/patch causes failure.
"""
import json
from pathlib import Path
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "work/unseen_morphology_baselines_20261028/upstream"
SOURCES = [
    ("dex-retargeting", "https://github.com/dexsuite/dex-retargeting.git",
     "3f56141bc8bd2760d5e452e382937269554ebb21", "src"),
    ("Semantics2Hands", "https://github.com/abcyzj/Semantics2Hands.git",
     "3b13d3591eb216ca7fd632b7d5a81a1354c8ac77", ""),
    ("pytorch3d", "https://github.com/facebookresearch/pytorch3d.git",
     "297020a4b1d7492190cb4a909cafbd2c81a12cb5", ""),
]


def git(path, *args, check=True):
    return subprocess.run(["git", "-c", "http.version=HTTP/1.1", "-C", str(path), *args],
                          check=check, text=True, capture_output=True)


def main():
    if not (Path(sys.prefix) / "conda-meta").is_dir() or Path(sys.prefix).name != "uhm-baselines":
        raise SystemExit("Activate conda environment uhm-baselines before running this script.")
    UPSTREAM.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url, commit, subdir in SOURCES:
        dest = UPSTREAM / name
        if not dest.exists():
            dest.mkdir()
            git(dest, "init", "-q")
            git(dest, "remote", "add", "origin", url)
        head = git(dest, "rev-parse", "--verify", "HEAD", check=False)
        if head.returncode:
            if git(dest, "remote", "get-url", "origin").stdout.strip() != url:
                raise RuntimeError(f"Unexpected source remote: {dest}")
            print(f"Fetching {name} @ {commit}", flush=True)
            git(dest, "fetch", "--depth=1", "origin", commit)
            git(dest, "checkout", "--detach", "FETCH_HEAD")
        if git(dest, "rev-parse", "HEAD").stdout.strip() != commit:
            raise RuntimeError(f"Preserving unexpected source checkout: {dest}")
        if name == "Semantics2Hands":
            patch = ROOT / "experiments/unseen_morphology_baselines_20261028/reproduction/s2h_compatibility.patch"
            if git(dest, "apply", "--check", str(patch), check=False).returncode == 0:
                git(dest, "apply", str(patch))
            else:
                git(dest, "apply", "--reverse", "--check", str(patch))
        paths.append(str(dest / subdir))
        print(f"Ready: {name}", flush=True)
    pth = Path(sysconfig.get_paths()["purelib"]) / "uhm_baseline_sources.pth"
    pth.write_text("\n".join(paths) + "\n")
    print(json.dumps({"python": sys.executable, "source_paths": paths, "pth": str(pth)}, indent=2))


if __name__ == "__main__":
    main()
