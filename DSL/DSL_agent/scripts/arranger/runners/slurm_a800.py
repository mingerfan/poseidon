"""Build an auto-exit A800 Slurm invocation and inspect its allocation."""

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess


_GPU_UUID = r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}"


@dataclass(frozen=True)
class SlurmA800Config:
    cluster: str = "dzeshell"
    partition: str = "dzagexclu12"
    cpus_per_task: int = 8
    gpus: int = 1
    time_limit: str = "00:45:00"
    job_name: str = "arranger-a800"
    node: str | None = None


def build_srun_command(config: SlurmA800Config, remote_argv: list[str]) -> list[str]:
    if config.cpus_per_task < 1 or config.gpus < 1 or not remote_argv:
        raise ValueError("Positive CPU and GPU counts and a command are required")
    if config.partition == "dzagexclu12" and config.gpus == 1 and config.cpus_per_task > 8:
        raise ValueError("dzagexclu12 permits up to eight CPUs for a single GPU")
    argv = ["srun", "-p", config.partition, "-N", "1", "-n", "1", "-c", str(config.cpus_per_task),
            f"--gres=gpu:{config.gpus}", "-t", config.time_limit, "--job-name", config.job_name]
    if config.node:
        argv.extend(("-w", config.node))
    return [*argv, *remote_argv]


def resolve_slurm_environment(env: Mapping[str, str] | None = None) -> dict:
    env = os.environ if env is None else env
    job = env.get("SLURM_JOB_ID", "").strip()
    if not job:
        raise ValueError("Run inside a Slurm allocation")
    device = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not re.fullmatch(rf"(?:[0-9]+|{_GPU_UUID})", device):
        raise ValueError("Expected one assigned GPU index or UUID")
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "-i", device, "--query-gpu=name,uuid", "--format=csv,noheader"],
            text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Unable to inspect the allocated GPU") from error
    name, separator, uuid = result.strip().partition(",")
    uuid = uuid.strip()
    if not separator or "A800" not in name or not re.fullmatch(_GPU_UUID, uuid):
        raise ValueError(f"Expected an allocated A800 with a full UUID, got {result.strip()!r}")
    return dict(job=job, node=env.get("SLURMD_NODENAME") or env.get("SLURM_NODELIST", ""),
                partition=env.get("SLURM_JOB_PARTITION", ""), device=device, gpu_uuid=uuid)


def validate_toolchain_binaries(hecate_opt: Path, runner: Path) -> dict:
    validated = {}
    for name, path in (("hecate_opt", hecate_opt), ("runner", runner)):
        path = path.resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"{name}: executable file required at {path}")
        validated[name] = dict(path=str(path), size_bytes=path.stat().st_size)
    return validated
