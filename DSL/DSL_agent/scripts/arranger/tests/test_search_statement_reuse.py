"""Statement reuse still normalizes constants and residual edges globally."""

import unittest

from arranger.cost import POSEIDON_GPU_PROFILE
from arranger.dsl.parser import parse
from arranger.lower import lower
from arranger.plan import record_dag
from arranger.search_budget import SearchBudget, SearchTimeout


SOURCE = '''@fhe.program(slots=1024)
def residual(x: Cipher[1,4]):
    a = pack(x, layout="flat")
    b = scale(a, c=0.25)
    c = scale(a, c={factor})
    d = add(b, c)
    return {outputs}
'''


def record(source, weights=None):
    program = parse(source)
    dag, recorder, _ = record_dag(lambda active: lower(program, weights or {}, active),
                                 program.header.slots, frontend_normalize=True, profile=POSEIDON_GPU_PROFILE)
    return dict(kind=dag.kind, args=dag.args, stats=dag.stats(), operands=dag.operands,
                stages=recorder.node_stage, calls=recorder.calls, outputs=recorder.output_nodes)


class StatementReuseTests(unittest.TestCase):
    def test_local_change_rebinds_constants_and_cross_region_reads(self):
        start = SOURCE.format(factor='0.25', outputs='d')
        changed = SOURCE.format(factor='0.5', outputs='(d, b)')
        expected = record(changed)
        budget = SearchBudget()
        with budget.scoped():
            first = record(start)
            result = record(changed)
        self.assertEqual(result, expected)
        self.assertNotEqual(result['operands'], first['operands'])
        self.assertGreaterEqual(budget.counts['statement_hits'], 1)
        self.assertGreater(budget.counts['statement_events_replayed'], 0)

    def test_interrupted_lowering_does_not_publish_statement_records(self):
        budget = SearchBudget()
        def fail(_):
            raise SearchTimeout('interrupted')
        with budget.scoped():
            with self.assertRaises(SearchTimeout):
                record_dag(fail, 64, frontend_normalize=True, profile=POSEIDON_GPU_PROFILE)
        self.assertFalse(budget.statement_cache)
