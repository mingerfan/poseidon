"""Filesystem locations derived from this checkout; importing this module has no side effects.

Layout convention (all relative to the workspace that contains the repository):

    <workspace>/Code/Poseidon        the repository (REPO)
    <workspace>/arranger_results     Arranger run directories (RESULTS_DIR)
    <workspace>/poseidon-work        toolchain builds, SDK and dataset records (WORK_ROOT)

Every location can be overridden by an environment variable. The old variable is
accepted when the new variable is unset. tools/nixrun.py forwards both into the
pure Nix shell (see ENV_VARS):

    POSEIDON_WORK_ROOT     poseidon-work root                     (default <workspace>/poseidon-work)
    POSEIDON_PLATFORM      platform directory name                (default aarch64-linux)
    ARRANGER_RESULTS_ROOT      Arranger results root (legacy PT_AGENT_RESULTS_ROOT)
    ARRANGER_HECATE_BUILD      Hecate/DaCapo build directory (legacy PT_HECATE_BUILD)
    ARRANGER_DACAPO_ROOT       DaCapo source tree (legacy PT_DACAPO_ROOT)
    ARRANGER_DACAPO_UPSTREAM   unmodified upstream DaCapo checkout (legacy PT_DACAPO_UPSTREAM)
    ARRANGER_ORION_ROOT        independent Orion checkout (legacy PT_ORION_ROOT)
    ARRANGER_ORBIT_ROOT        independent Orbit checkout (legacy PT_ORBIT_ROOT)
    ARRANGER_INTAKE_PYTHON     Python executable for original-model intake (legacy PT_INTAKE_PYTHON)
    ARRANGER_PAPER_DATA_PYTHON Python executable for paper data conversion (legacy PT_PAPER_DATA_PYTHON)

PT_RESULTS is deliberately not read here: it names the output directory of one outer run, and inner
(Nix --pure) code must not depend on it.
"""

import os
from pathlib import Path

_LEGACY_ENV = {
    "ARRANGER_RESULTS_ROOT": "PT_AGENT_RESULTS_ROOT",
    "ARRANGER_HECATE_BUILD": "PT_HECATE_BUILD",
    "ARRANGER_DACAPO_ROOT": "PT_DACAPO_ROOT",
    "ARRANGER_DACAPO_UPSTREAM": "PT_DACAPO_UPSTREAM",
    "ARRANGER_ORION_ROOT": "PT_ORION_ROOT",
    "ARRANGER_ORBIT_ROOT": "PT_ORBIT_ROOT",
    "ARRANGER_INTAKE_PYTHON": "PT_INTAKE_PYTHON",
    "ARRANGER_PAPER_DATA_PYTHON": "PT_PAPER_DATA_PYTHON",
}
ENV_VARS = ("POSEIDON_WORK_ROOT", "POSEIDON_PLATFORM", *_LEGACY_ENV, *_LEGACY_ENV.values())


def _env_path(name: str, default: Path | None) -> Path | None:
    value = os.environ.get(name)
    if (not value or not value.strip()) and name in _LEGACY_ENV:
        value = os.environ.get(_LEGACY_ENV[name])
    return Path(value).expanduser() if value and value.strip() else default


REPO = Path(__file__).resolve().parents[4]
WORKSPACE = REPO.parents[1]
_NEW_RESULTS = WORKSPACE / "arranger_results"
_OLD_RESULTS = WORKSPACE / "pt_agent_results"
RESULTS_DIR = _env_path("ARRANGER_RESULTS_ROOT",
                        _OLD_RESULTS if not _NEW_RESULTS.exists() and _OLD_RESULTS.exists() else _NEW_RESULTS)
WORK_ROOT = _env_path("POSEIDON_WORK_ROOT", WORKSPACE / "poseidon-work")
PLATFORM = os.environ.get("POSEIDON_PLATFORM") or "aarch64-linux"
PLATFORM_DIR = WORK_ROOT / "platforms" / PLATFORM
WORK_RESULTS = PLATFORM_DIR / "results"

# Compiler toolchain (see DSL/DSL_agent/scripts/arranger/README.md for how to build it).
# Default since 2026-10-30: the same source with the Qwen25 R121 bootstrap-window change
# (STATUS "R121 自举段预算修正对齐"). Set PT_HECATE_BUILD to
# WORK_RESULTS/agent-current-dacapo-build-r1712/build to reproduce earlier results.
HECATE_BUILD = _env_path("ARRANGER_HECATE_BUILD", WORK_RESULTS / "agent-dacapo-bootwindow-20261030/build")
DACAPO_ROOT = _env_path("ARRANGER_DACAPO_ROOT", REPO / "third_party/ckks-runtime/third_party/dacapo")
DACAPO_UPSTREAM = _env_path("ARRANGER_DACAPO_UPSTREAM", REPO / "third_party/dacapo")
ORION_ROOT = _env_path("ARRANGER_ORION_ROOT", WORKSPACE / "baselines/orion")
ORBIT_ROOT = _env_path("ARRANGER_ORBIT_ROOT", WORKSPACE / "baselines/orbit")
INTAKE_PYTHON = _env_path("ARRANGER_INTAKE_PYTHON", PLATFORM_DIR / "venvs/intake-2.0.1-cpu/bin/python")
PAPER_DATA_PYTHON = _env_path("ARRANGER_PAPER_DATA_PYTHON", None)
PROFILES_DIR = Path(__file__).resolve().parent / "compiler_profiles"


def pt_result(*parts: str) -> Path:
    """A path inside the Arranger results directory."""
    return RESULTS_DIR.joinpath(*parts)


arranger_result = pt_result


def work_result(*parts: str) -> Path:
    """A path inside the platform results directory of poseidon-work."""
    return WORK_RESULTS.joinpath(*parts)
