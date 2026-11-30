"""Materialize the GPU kernels used by the 6157b3f native bootstrap profiles."""
from pathlib import Path
import filecmp
import shutil
import subprocess
import sys
import tempfile

vendor, include = map(Path, sys.argv[1:])
include.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=include.parent) as tmp:
    root = Path(tmp)
    subprocess.run(["tar", "-xzf", vendor / "upstream-be4bc9f5.tar.gz", "-C", root], check=True)
    for name in ("local.patch", "native.patch"):
        subprocess.run(["patch", "--batch", "--silent", "-p1", "-i", vendor / name],
                       cwd=root, check=True)
    gpu = root / "src/poseidon/gpu"
    for path in gpu.rglob("*"):
        if path.suffix not in {".h", ".cpp", ".cu", ".cuh"}:
            continue
        dest = include / "poseidon/gpu" / path.relative_to(gpu)
        if not dest.exists() or not filecmp.cmp(path, dest, shallow=False):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
