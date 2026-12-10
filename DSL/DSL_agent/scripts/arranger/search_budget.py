"""One task clock and task-local caches for precision tuning."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import time


_ACTIVE = ContextVar('pt_agent_search', default=None)
LANES = ('model', 'gpu')
LLM_MODES = ('rules', 'rank', 'combine')
SCHEDULES = ('legacy', 'r14m2')
CACHE_LIMIT = 1536 * 2**20


class SearchTimeout(RuntimeError):
    pass


def write_result(path, value):
    """Commit complete records atomically, leaving an existing result on interruption."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


class SearchBudget:
    def __init__(self, *, started=None, combined=False, clock=time.monotonic,
                 artifacts=None, llm_mode='rules', seconds=300, reuse=True, packed_validation=False,
                 schedule='legacy', dual_models=False, model_index=0, windowed_mock=None):
        self.clock = clock
        self.started = clock() if started is None else started
        if not math.isfinite(self.started) or not 0 < seconds <= 300:
            raise ValueError('Invalid search clock or duration')
        if llm_mode not in LLM_MODES:
            raise ValueError('Invalid search LLM mode')
        self.end = self.started + seconds
        self.model_exploration = self._at(140 if combined else 245)
        self.model_end = self._at(180 if combined else 285)
        if schedule not in SCHEDULES or model_index not in (0, 1) or (
                dual_models and schedule != 'r14m2') or (model_index and not dual_models):
            raise ValueError('Invalid search schedule or model lane')
        self.schedule = schedule
        self.dual_models = dual_models
        self.model_index = model_index
        self.model_start = self._at(0)
        self.verification_cap_s = 40.0
        self.verification_reserve_s = 10.0
        if schedule == 'r14m2':
            self.verification_cap_s = None
            if dual_models:
                start, exploration, end = ((0, 95, 142), (145, 245, 288))[model_index]
                self.model_start, self.model_exploration, self.model_end = map(self._at, (start, exploration, end))
                self.verification_reserve_s = 25.0
            else:
                self.model_exploration, self.model_end = map(self._at, (165, 290))
                self.verification_reserve_s = 80.0
        self.gpu_exploration = self._at(260)
        self.gpu_dispatch = self._at(285)
        self.deadline = self.end
        self.full_search = True
        self.reuse = reuse
        self.packed_validation = packed_validation
        self.windowed_mock = bool(
            (windowed_mock is None or windowed_mock) and packed_validation and schedule == 'r14m2'
            and os.environ.get('PT_AGENT_WINDOWED_MOCK') != '0')
        self.llm_mode = llm_mode
        self.artifacts = Path(artifacts) if artifacts is not None else None
        self.counts = Counter()
        self.placement_cache = OrderedDict()
        self.row_cache = OrderedDict()
        self.lowering_cache = OrderedDict()
        self.statement_cache = OrderedDict()
        self.statement_bytes = 0
        self.estimate_cache = OrderedDict()
        self.region_cache = OrderedDict()
        self.component_cache = OrderedDict()
        self.mock_cache = OrderedDict()
        self.region_bytes = self.component_bytes = self.mock_bytes = 0
        self.region_identity = None
        self.timing = {}

    def cache_store(self, family, entries, *, limit=CACHE_LIMIT):
        cache = getattr(self, f'{family}_cache')
        size_name = f'{family}_bytes'
        other_size = self.region_bytes + self.component_bytes + self.mock_bytes - getattr(self, size_name)
        available = max(0, min(limit, CACHE_LIMIT - other_size))
        size = getattr(self, size_name)
        for key, (entry_size, entry) in entries.items():
            if entry_size > available:
                continue
            if key in cache:
                size -= cache.pop(key)[0]
            while size + entry_size > available:
                size -= cache.popitem(last=False)[1][0]
            cache[key] = (entry_size, entry)
            size += entry_size
        setattr(self, size_name, size)

    def verification_end(self, started):
        if self.verification_cap_s is None:
            return self.model_end
        return min(self.model_end, started + self.verification_cap_s)

    def _at(self, offset):
        return min(self.end, self.started + offset)

    def remaining_seconds(self):
        return max(0.0, self.deadline - self.clock())

    @contextmanager
    def scoped(self, *, deadline=None, full_search=None):
        previous = self.deadline, self.full_search
        if deadline is not None:
            self.deadline = min(deadline, self.deadline)
        if full_search is not None:
            self.full_search = full_search
        token = _ACTIVE.set(self)
        try:
            yield self
        finally:
            _ACTIVE.reset(token)
            self.deadline, self.full_search = previous

    def save_candidate(self, lane, candidate):
        if lane not in LANES:
            raise ValueError('Invalid search lane')
        if self.artifacts is not None:
            self.artifacts.mkdir(parents=True, exist_ok=True)
            write_result(self.artifacts / f'{lane}-candidate.json', candidate)


def current_search():
    return _ACTIVE.get()


def check_deadline():
    budget = current_search()
    if budget is not None and not budget.remaining_seconds():
        raise SearchTimeout('precision tuning deadline reached')


def budget_from_env(lane):
    """Use an absolute task clock provided by the local search supervisor."""
    if lane not in LANES:
        raise ValueError('Invalid search lane')
    started = os.environ.get('PT_AGENT_SEARCH_STARTED')
    if started is None:
        return None
    if os.environ.get('PT_AGENT_SEARCH_LANE') != lane:
        raise ValueError('Search worker entered the wrong lane')
    return SearchBudget(started=float(started),
                        combined=os.environ.get('PT_AGENT_SEARCH_COMBINED') == '1',
                        artifacts=os.environ['PT_AGENT_SEARCH_ARTIFACTS'],
                        llm_mode=os.environ.get('PT_AGENT_SEARCH_LLM_MODE', 'rules'),
                        seconds=float(os.environ.get('PT_AGENT_SEARCH_SECONDS', '300')),
                        packed_validation=lane == 'model' and os.environ.get('PT_AGENT_SEARCH_PACKED_VALIDATION') == '1',
                        schedule=os.environ.get('PT_AGENT_SEARCH_SCHEDULE', 'legacy'),
                        dual_models=os.environ.get('PT_AGENT_SEARCH_DUAL_MODELS') == '1',
                        model_index=int(os.environ.get('PT_AGENT_SEARCH_MODEL_INDEX', '0')))
