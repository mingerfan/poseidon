"""Small fixtures for private Qwen component recovery and admission."""

import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arranger.dsl.parser import parse
from arranger.experiments.qwen_archive_recover import (
    PRIMARY_SOURCE, authorized_sample_ids, load_indexed_text, recover_archive, validate_token_layout,
)
from arranger.experiments.qwen_component_cost import component_report
from arranger.models.mapped_info import inspect_component_weight_headers, load_component_mapped_weights


class QwenRecoveryTests(unittest.TestCase):
    def test_stored_mapping_selects_exact_references_and_closes(self):
        program = parse('''@fhe.program(slots=1024)
def classifier(x: Cipher[1,2]):
    a = pack(x, layout="flat")
    b = linear(a,w=W["used"])
    return b
''')
        segment = SimpleNamespace(program=program, weight_shapes=(('used', (2, 2)),))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'graph').mkdir()
            (root/'model_info.json').write_text('{"graph":"graph"}')
            archive = root/'graph/weights.npz'
            expected = np.arange(4, dtype=np.float64).reshape(2, 2)
            np.savez(archive, used=expected, other=np.ones(5))
            self.assertEqual(inspect_component_weight_headers(root), {'used': (2, 2), 'other': (5,)})
            with load_component_mapped_weights(root, segment) as weights:
                self.assertEqual(set(weights), {'used'})
                value = weights['used']
                self.assertIsInstance(value, np.memmap)
                self.assertFalse(value.flags.writeable)
                np.testing.assert_array_equal(value, expected)
                mapping = value._mmap
            self.assertTrue(mapping.closed)
            self.assertEqual(weights, {})
            np.savez(archive, other=np.ones(5))
            with self.assertRaisesRegex(ValueError, 'Missing component members'):
                with load_component_mapped_weights(root, segment):
                    self.fail('Missing weight was admitted')
            np.savez_compressed(archive, used=expected)
            with self.assertRaisesRegex(ValueError, 'ZIP_STORED'):
                with load_component_mapped_weights(root, segment):
                    self.fail('Compressed weight was admitted')

    def test_authorized_records_only_and_mask_invariants(self):
        split = dict(sample_ids=[f'row-{i}' for i in range(223)], calibration=list(range(23)),
                     heldout=list(range(23, 43)), confirm=list(range(43, 63)),
                     report=list(range(63, 223)))
        auth = authorized_sample_ids(split)
        ids = (*auth['calibration'], *auth['heldout'])
        with patch.object(Path, 'open', side_effect=AssertionError('unexpected sample access')):
            for excluded in ('row-43', 'row-63'):
                with self.assertRaisesRegex(ValueError, 'outside'):
                    load_indexed_text('samples.jsonl', {excluded: (0, 9)}, [excluded], allowed=ids)
            with self.assertRaisesRegex(ValueError, 'trusted byte index'):
                load_indexed_text('samples.jsonl', None, ids, allowed=ids)
        with TemporaryDirectory() as directory:
            path = Path(directory)/'indexed.jsonl'
            chunks = [json.dumps({'sample_id': sample, 'text': sample}).encode() for sample in ids]
            offsets = {}
            with path.open('wb') as file:
                file.write(b'absent from index\n')
                for sample, chunk in zip(ids, chunks, strict=True):
                    offsets[sample] = (file.tell(), len(chunk))
                    file.write(chunk+b'\n')
            self.assertEqual(load_indexed_text(path, offsets, ids, allowed=ids), list(ids))
        mask = np.zeros((2, 32))
        sel = np.zeros_like(mask)
        mask[0, :5] = mask[1, :32] = 1
        sel[0, 4] = sel[1, 31] = 1
        validate_token_layout(mask, sel)
        sel[0, 4], sel[0, 5] = 0, 1
        with self.assertRaisesRegex(ValueError, 'selector'):
            validate_token_layout(mask, sel)

    def test_component_only_preserves_three_columns(self):
        gib = 1024**3
        layer = dict(peak_rss_bytes=2*gib, planning_s=17, replay_s=4)
        head = dict(peak_rss_bytes=3*gib, planning_s=14, replay_s=3)
        result = component_report(layer, head, samples_verified=False)
        self.assertEqual(result['status'], 'S3-QWEN-COMPONENT-ONLY')
        self.assertFalse(result['admit_p3b'])
        self.assertEqual(result['components'], {'layer0': layer, 'head': head})
        for key in ('component_proxy', 'verified_mutated_component_replay',
                    'full_25_component_boundary_verification'):
            self.assertIsNone(result[key])
        self.assertTrue(component_report(layer, head, samples_verified=True)['admit_p3b'])
        self.assertFalse(component_report(dict(layer, planning_s=42), head,
                                          samples_verified=True)['admit_p3b'])

    def test_archive_restores_only_whitelisted_members(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root/'results.tar.gz'
            excluded = 'pt_agent_results/r10-paper-qwen-import-20261115/worker/text-input/samples.jsonl'
            with tarfile.open(archive, 'w:gz') as tar:
                for name, payload in ((excluded, b'excluded\n'), (PRIMARY_SOURCE, b'allowed\n')):
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))
            restored = root/'restore'
            evidence = recover_archive(archive, restored)
            self.assertEqual(evidence['restored'], {PRIMARY_SOURCE: 8})
            self.assertFalse((restored/excluded).exists())
            self.assertEqual((restored/PRIMARY_SOURCE).read_bytes(), b'allowed\n')


if __name__ == '__main__':
    unittest.main()
