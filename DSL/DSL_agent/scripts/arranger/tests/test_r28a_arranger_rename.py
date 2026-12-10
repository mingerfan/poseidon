"""R28a package migration and runtime-path compatibility checks."""

import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest


PACKAGE = Path(__file__).resolve().parents[1]
SCRIPTS = PACKAGE.parent
SPEC = SCRIPTS.parent / 'docs/arranger/specs/R28a-rename-pt-agent-to-arranger.md'


class ArrangerRenameTests(unittest.TestCase):
    def test_t1_imports_and_retired_module_references(self):
        for module in ('arranger', 'arranger.paths', 'arranger.dsl.parser',
                       'arranger.lower', 'arranger.plan'):
            self.assertEqual(importlib.import_module(module).__name__, module)

        cases = re.findall(r'^[ \t]+arranger/tests/(test_r[^\s]+\.py)',
                           SPEC.read_text(encoding='utf-8'), re.MULTILINE)
        files = [name for name in cases if name != Path(__file__).name]
        self.assertEqual(len(set(files)), 29)
        eligible = {'.py', '.sh', '.json'}
        productions = [
            path for path in PACKAGE.rglob('*') if path.is_file()
            and (path.suffix in eligible or path.name == 'README.md')
            and path.relative_to(PACKAGE).parts[0] not in ('experiments', 'tests')
            and not set(path.relative_to(PACKAGE).parts) & {'out', '__pycache__'}
        ]
        retired = re.compile(r'\b(?:from|import)[ \t]+pt_agent\b|-m[ \t]+pt_agent\.')
        violations = [str(path.relative_to(PACKAGE))
                      for path in (*productions, *(PACKAGE/'tests'/name for name in files))
                      if retired.search(path.read_text(encoding='utf-8'))]
        self.assertEqual(violations, [])

    def test_t2_cli_executable_and_help(self):
        entry = SCRIPTS/'arranger-cli'
        self.assertTrue(entry.is_file())
        self.assertTrue(os.access(entry, os.X_OK))
        process = subprocess.run([sys.executable, '-B', str(entry), '--help'], cwd=SCRIPTS,
                                 capture_output=True, text=True, timeout=30)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn('usage:', process.stdout)

    def test_t3_environment_priority_and_forwarding(self):
        script = """from arranger import paths
from arranger.tools.nixrun import forwarded_env
import json
print(json.dumps((str(paths.RESULTS_DIR), paths.ENV_VARS, forwarded_env(),
                  paths.arranger_result('probe') == paths.pt_result('probe'))))
"""
        env = os.environ.copy()
        env.pop('ARRANGER_RESULTS_ROOT', None)
        env['PT_AGENT_RESULTS_ROOT'] = '/tmp/legacy_r28a'
        cases = (
            (env, '/tmp/legacy_r28a'),
            (dict(env, ARRANGER_RESULTS_ROOT='/tmp/new_r28a'), '/tmp/new_r28a'),
        )
        for settings, expected in cases:
            with self.subTest(results_dir=expected):
                process = subprocess.run([sys.executable, '-B', '-c', script], cwd=SCRIPTS,
                                         env=settings, check=True, capture_output=True, text=True,
                                         timeout=30)
                directory, keys, forwarded, aliases_agree = json.loads(process.stdout)
                self.assertEqual(directory, expected)
                self.assertTrue({'ARRANGER_RESULTS_ROOT', 'PT_AGENT_RESULTS_ROOT'} <= set(keys))
                self.assertIn('PT_AGENT_RESULTS_ROOT=/tmp/legacy_r28a', forwarded)
                if 'ARRANGER_RESULTS_ROOT' in settings:
                    self.assertIn('ARRANGER_RESULTS_ROOT=/tmp/new_r28a', forwarded)
                self.assertTrue(aliases_agree)

    def test_t4_plan_source_prefix(self):
        from arranger.dsl.parser import parse
        from arranger.plan import plan_program

        program = parse('''@fhe.program(slots=1024, refresh="agent", placement="program-plan",
                          l_max=5, boot_out_level=5)
def tiny(x: Cipher[1,4]):
    p = pack(x, layout="flat")
    y = add(p, p)
    return y
''')
        plan, _, _ = plan_program(program, {})
        self.assertTrue(plan['source'].startswith('arranger.lower'), plan['source'])
        self.assertNotIn('pt_agent', plan['source'])


if __name__ == '__main__':
    unittest.main()
