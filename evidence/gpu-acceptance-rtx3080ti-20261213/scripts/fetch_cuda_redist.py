#!/usr/bin/env python3
"""Download selected CUDA redist components, verify sha256 against the official
manifest, and merge them into one user-space toolkit prefix.

usage: fetch_cuda_redist.py MANIFEST_JSON DOWNLOAD_DIR PREFIX name [name ...]
Each archive has a single top-level directory, which is stripped. A file that an
earlier component already provided is kept only if its content is identical.
"""
import hashlib, json, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path

manifest = json.load(open(sys.argv[1]))
download_dir, prefix = Path(sys.argv[2]), Path(sys.argv[3])
names = sys.argv[4:]
BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
prefix.mkdir(parents=True, exist_ok=False)

for name in names:
    entry = manifest[name]["linux-x86_64"]
    rel, want = entry["relative_path"], entry["sha256"]
    d = download_dir / name
    d.mkdir(parents=True, exist_ok=False)
    archive = d / Path(rel).name
    print(f"{name}: downloading {Path(rel).name}", flush=True)
    subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "3", "-m", "900", "-o", str(archive), BASE + rel], check=True)
    got = hashlib.sha256(archive.read_bytes()).hexdigest()
    if got != want:
        raise SystemExit(f"{name}: sha256 mismatch: manifest {want} download {got}")
    (d / "verified.sha256").write_text(f"{got}  {Path(rel).name}\n")
    members = [m.name for m in tarfile.open(archive).getmembers()]
    tops = {n.split("/")[0] for n in members}
    if len(tops) != 1:
        raise SystemExit(f"{name}: expected one top-level directory, got {sorted(tops)}")
    top = tops.pop()
    for n in members:
        p = Path(n)
        if p.is_absolute() or ".." in p.parts:
            raise SystemExit(f"unsafe or unexpected member path: {n}")
    staging = Path(tempfile.mkdtemp(dir=str(d)))
    subprocess.run(["tar", "-xJf", str(archive), "-C", str(staging), "--no-same-owner", "--strip-components=1"], check=True)
    print(f"{name}: sha256 ok, {archive.stat().st_size / 1e6:.1f} MB, {len(members)} entries", flush=True)
    for src in sorted(p for p in staging.rglob("*") if p.is_file()):
        relp = src.relative_to(staging)
        dst = prefix / relp
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if dst.read_bytes() == src.read_bytes():
                continue
            if relp.parts[0] == "LICENSE" or relp.as_posix() in ("version.json", "README.md"):
                continue
            raise SystemExit(f"{name}: conflicting file {relp}")
            continue
        shutil.copy2(src, dst)
    shutil.copy2(staging / "LICENSE", d / f"LICENSE-{name}")
    shutil.rmtree(staging)
    archive.unlink()
    print(f"{name}: merged", flush=True)
print("done")
