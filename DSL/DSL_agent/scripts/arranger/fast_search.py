"""Supervise prepared model and GPU tuning workers on one 300-second clock."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .search_budget import LLM_MODES, SCHEDULES, SearchBudget, write_result


def _final_verification_deadline(path, budget):
    if not path.is_file():
        return None
    progress = json.loads(path.read_text())
    if progress.get('phase') != 'final_quality':
        return None
    deadline = progress.get('terminal_deadline')
    if type(deadline) in (float, int) and budget.started < deadline <= budget.model_end:
        return deadline
    return None


def _run_lane(command, lane, deadline, budget, combined, llm_budget_path, llm_call_limit,
              packed_validation):
    started = budget.clock()
    if started >= deadline:
        return dict(status='deadline', seconds=0)
    env = dict(os.environ, PT_AGENT_SEARCH_STARTED=str(budget.started),
               PT_AGENT_SEARCH_SECONDS=str(budget.end - budget.started),
               PT_AGENT_SEARCH_COMBINED=str(int(combined)), PT_AGENT_SEARCH_LANE=lane,
               PT_AGENT_SEARCH_ARTIFACTS=str(budget.artifacts), PT_AGENT_SEARCH_LLM_MODE=budget.llm_mode,
               PT_AGENT_SEARCH_PACKED_VALIDATION=str(int(packed_validation)),
               PT_AGENT_SEARCH_SCHEDULE=budget.schedule,
               PT_AGENT_SEARCH_DUAL_MODELS=str(int(budget.dual_models)),
               PT_AGENT_SEARCH_MODEL_INDEX=str(budget.model_index))
    scripts = str(Path(__file__).resolve().parents[1])
    python_path = env.get('PYTHONPATH')
    env['PYTHONPATH'] = os.pathsep.join((scripts, python_path)) if python_path else scripts
    env.pop('PT_AGENT_SEARCH_LLM_BUDGET_PATH', None)
    env.pop('PT_AGENT_SEARCH_LLM_CALL_LIMIT', None)
    if llm_budget_path is not None:
        env['PT_AGENT_SEARCH_LLM_BUDGET_PATH'] = str(llm_budget_path)
        env['PT_AGENT_SEARCH_LLM_CALL_LIMIT'] = str(llm_call_limit)
    with (budget.artifacts / f'{lane}.log').open('x') as stream:
        try:
            process = subprocess.Popen(command, env=env, start_new_session=True,
                                       stdout=stream, stderr=subprocess.STDOUT)
        except OSError as exc:
            return dict(status='launch_failed', error=type(exc).__name__, seconds=budget.clock()-started)
        timed_out = False
        final_deadline = None
        progress = budget.artifacts / 'model-progress.json'
        try:
            while True:
                if lane == 'model' and final_deadline is None:
                    final_deadline = _final_verification_deadline(progress, budget)
                active_deadline = min(deadline, final_deadline) if final_deadline is not None else deadline
                remaining = max(0, active_deadline - budget.clock())
                try:
                    process.wait(timeout=min(remaining, .25) if lane == 'model' else remaining)
                    break
                except subprocess.TimeoutExpired:
                    if budget.clock() >= active_deadline:
                        timed_out = True
                        break
        finally:
            # A worker can have outstanding children even when its leader has exited.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    return dict(status='deadline' if timed_out else 'finished' if process.returncode == 0 else 'failed',
                deadline_phase='final_quality' if timed_out and final_deadline is not None else None,
                returncode=process.returncode, seconds=budget.clock()-started,
                candidate=(budget.artifacts / f'{lane}-candidate.json').is_file())


def supervise(*, artifacts, model=None, gpu=None, llm_mode='rules',
              llm_budget_path=None, llm_call_limit=450, seconds=300, packed_validation=False,
              schedule='legacy', qwen=None):
    if qwen is not None and (model is None or gpu is not None or schedule != 'r14m2'):
        raise ValueError('Dual-model search requires BERT and Qwen CPU workers under r14m2')
    commands = {lane: command for lane, command in
                (('model', model), ('gpu', gpu), ('qwen', qwen)) if command is not None}
    if not commands or any(not isinstance(cmd, (tuple, list)) or not cmd or
                           any(not isinstance(arg, str) or not arg for arg in cmd) for cmd in commands.values()):
        raise ValueError('Expected at least one nonempty worker argument list')
    if llm_budget_path is not None:
        llm_budget_path = Path(llm_budget_path).resolve(strict=True)
        if type(llm_call_limit) is not int or llm_call_limit <= 0 or not llm_budget_path.is_file():
            raise ValueError('Expected an existing Provider ledger and a positive call limit')
    artifacts = Path(artifacts).resolve()
    artifacts.mkdir(parents=True, exist_ok=False)
    combined = gpu is not None and model is not None
    budget = SearchBudget(combined=combined, artifacts=artifacts, llm_mode=llm_mode, seconds=seconds,
                          schedule=schedule, dual_models=qwen is not None)
    deadlines = {'model': budget.model_end, 'gpu': budget.gpu_dispatch}
    result = dict(budget_seconds=seconds, llm_mode=llm_mode, packed_validation=packed_validation, lanes={})
    if schedule != 'legacy':
        result['schedule'] = schedule
    for lane, command in commands.items():
        worker_budget = budget
        if qwen is not None:
            worker_budget = SearchBudget(started=budget.started, artifacts=artifacts / lane,
                                         llm_mode=llm_mode, seconds=seconds, schedule=schedule,
                                         dual_models=True, model_index=int(lane == 'qwen'))
            worker_budget.artifacts.mkdir()
            while worker_budget.clock() < worker_budget.model_start:
                time.sleep(max(0, min(1, worker_budget.model_start - worker_budget.clock())))
        worker_lane = 'model' if lane == 'qwen' else lane
        deadline = worker_budget.model_end if worker_lane == 'model' else deadlines[lane]
        result['lanes'][lane] = _run_lane(command, worker_lane, deadline, worker_budget, combined,
                                          llm_budget_path, llm_call_limit, packed_validation)
    result['seconds'] = time.monotonic() - budget.started
    write_result(artifacts / 'REPORT.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, help='Prepared model, calibration and held-out samples')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--model-program', type=Path)
    source.add_argument('--model-session', type=Path, help='Saved Agent session pending tuning')
    parser.add_argument('--model-profile', default='qwen48')
    parser.add_argument('--model-prompt-version')
    parser.add_argument('--model-engine-profile', choices=('mock', 'tensor'))
    parser.add_argument('--model-tune-rule')
    parser.add_argument('--budget-schedule', choices=SCHEDULES, default='legacy')
    parser.add_argument('--qwen-model-dir', type=Path)
    parser.add_argument('--qwen-program', type=Path)
    parser.add_argument('--packed-validation', action='store_true',
                        help='Use the copy-eliding Agent Mock backend in model validation')
    parser.add_argument('--gpu-package', type=Path, help='Frozen 8192-slot Poseidon GPU export')
    parser.add_argument('--gpu-weights', type=Path)
    parser.add_argument('--boot-slot-mask', action='store_true')
    parser.add_argument('--boot-slot-mask-per-site', action='store_true',
                        help='Use a different fixed balanced mask at each Agent Boot site')
    parser.add_argument('--gpu-sensitivity-fixture', type=Path,
                        help='Frozen sample input for ideal output sensitivity')
    parser.add_argument('--llm-mode', choices=LLM_MODES, default='rules')
    parser.add_argument('--llm-budget-path', type=Path, help='Existing shared Provider call ledger')
    parser.add_argument('--llm-call-limit', type=int, default=450,
                        help='Authorized absolute count for the supplied Provider ledger')
    args = parser.parse_args()
    if (args.llm_mode != 'rules') != (args.llm_budget_path is not None):
        parser.error('rank and combine modes require --llm-budget-path; rules mode runs offline')
    if bool(args.model_dir) != bool(args.model_program or args.model_session):
        parser.error('model lane requires --model-dir and a saved --model-program or --model-session')
    if bool(args.qwen_model_dir) != bool(args.qwen_program) or (args.qwen_program and (
            args.model_dir is None or args.gpu_package is not None or args.budget_schedule != 'r14m2')):
        parser.error('Qwen peer requires a model directory, program and an r14m2 BERT CPU lane')
    if (bool(args.gpu_package) != bool(args.gpu_weights)
            or ((args.boot_slot_mask or args.gpu_sensitivity_fixture) and not args.gpu_package)):
        parser.error('GPU lane requires --gpu-package and --gpu-weights')
    if args.boot_slot_mask_per_site and not args.boot_slot_mask:
        parser.error('--boot-slot-mask-per-site requires --boot-slot-mask')
    if args.packed_validation and args.model_dir is None:
        parser.error('--packed-validation requires a model worker')
    if args.model_dir is None and args.gpu_package is None:
        parser.error('supply at least one lane')
    model = gpu = qwen = None
    if args.qwen_program:
        qwen = [sys.executable, '-B', '-m', 'arranger.experiments.fast_tune_saved',
                '--model-dir', str(args.qwen_model_dir), '--program', str(args.qwen_program)]
    if args.model_dir is not None:
        model = [sys.executable, '-B', '-m', 'arranger.experiments.fast_tune_saved',
                 '--model-dir', str(args.model_dir), '--profile', args.model_profile]
        model.extend(('--program', str(args.model_program)) if args.model_program is not None else
                     ('--session', str(args.model_session)))
        for name, value in (('--prompt-version', args.model_prompt_version),
                            ('--engine-profile', args.model_engine_profile),
                            ('--tune-rule', args.model_tune_rule)):
            if value is not None:
                model.extend((name, value))
    if args.gpu_package is not None:
        gpu = [sys.executable, '-B', str(args.gpu_package / 'trace_model.py'),
               '--gpu-physical-search', '--weights', str(args.gpu_weights),
               '--output-dir', str(args.artifacts / 'gpu-trace')]
        if args.boot_slot_mask:
            gpu.append('--boot-slot-mask')
        if args.boot_slot_mask_per_site:
            gpu.append('--boot-slot-mask-per-site')
        if args.gpu_sensitivity_fixture is not None:
            gpu.extend(('--gpu-sensitivity-fixture', str(args.gpu_sensitivity_fixture)))
    result = supervise(artifacts=args.artifacts, model=model, gpu=gpu, llm_mode=args.llm_mode,
                       llm_budget_path=args.llm_budget_path, llm_call_limit=args.llm_call_limit,
                       packed_validation=args.packed_validation, schedule=args.budget_schedule, qwen=qwen)
    print(json.dumps(result))
    return int(any(row['status'] not in ('finished', 'deadline') for row in result['lanes'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
