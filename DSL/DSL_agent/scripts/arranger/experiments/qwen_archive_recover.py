"""Selectively restore and audit the original R14-M2a2 Qwen component inputs."""

import argparse
import gzip
import json
from pathlib import Path
import resource
import shutil
import sys
import tarfile


RESULTS = 'pt_agent_results'
REBASED = f'{RESULTS}/qwen-normalization-rebased-20261115'
MODEL = f'{REBASED}/work/import/model_info'
CROSS_IMPORT = f'{RESULTS}/r11-paper-qwen-import-20261115'
TOKENIZER = f'{RESULTS}/preparation-20261115/models/Qwen2-0.5B'
RETAINED = f'{RESULTS}/qwen-retained13-component-program-plan-recovery-20261117'
BACKUP = f'{RESULTS}/qwen-unit-width-newton7-count-corrected-20261115'
PRIMARY_SOURCE = f'{RETAINED}/session/sources/iteration-13.ptdsl'
BACKUP_SOURCE = f'{BACKUP}/worker/diagnostic-program.ptdsl'
SAMPLE_PROVENANCE = (
    f'{RETAINED}/guard-samples.jsonl',
    f'{RETAINED}/source/source_rows.json',
    f'{RESULTS}/r10-paper-qwen-import-20261115/worker/text-input/source_rows.json',
)
WEIGHTS = f'{MODEL}/graph/weights.npz'
ALLOWLIST = frozenset((
    f'{MODEL}/model_info.json', f'{MODEL}/graph/graph.json', WEIGHTS,
    f'{REBASED}/result.json', f'{REBASED}/work/import/worker_result.json',
    f'{CROSS_IMPORT}/result.json', f'{CROSS_IMPORT}/worker/worker_result.json',
    f'{CROSS_IMPORT}/worker/model_info/model_info.json',
    *(f'{TOKENIZER}/{name}' for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                                        'vocab.json', 'merges.txt', 'generation_config.json')),
    PRIMARY_SOURCE, f'{RETAINED}/calibration.json', f'{RETAINED}/result.json',
    BACKUP_SOURCE, f'{BACKUP}/result.json', *SAMPLE_PROVENANCE,
))


def _write_json(path, record):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)


def _listed_members(manifest):
    """Read the supplied path index in bounded chunks, without any payloads."""
    candidates = set()
    pending = b''
    allowed = {name.encode(): name for name in ALLOWLIST}
    with Path(manifest).open('rb') as index:
        while block := index.read(1024*1024):
            names = (pending + block).split(b'\0')
            pending = names.pop()
            for name in names:
                match = allowed.get(name.removeprefix(b'./'))
                if match is not None:
                    candidates.add(match)
    if pending:
        raise ValueError('Incomplete NUL-delimited archive manifest')
    return candidates


def recover_archive(archive, output, *, manifest=None):
    """Read archive headers until all selected regular files have been copied."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    remaining = set(ALLOWLIST) if manifest is None else _listed_members(manifest)
    restored = {}
    # GzipFile limits each decompressed read. TarFile's compressed stream
    # expands whole compressed input blocks at once, including skipped files.
    with gzip.open(archive, 'rb') as data, tarfile.open(fileobj=data, mode='r|', bufsize=1024*1024) as source:
        for member in source:
            source.members.clear()
            name = member.name.removeprefix('./')
            if name not in remaining:
                continue
            if not member.isfile():
                raise ValueError(f'Selected archive member is not a regular file: {name}')
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name+'.partial')
            with source.extractfile(member) as stream, partial.open('xb') as destination:
                shutil.copyfileobj(stream, destination, length=1024*1024)
            partial.rename(target)
            restored[name] = member.size
            remaining.remove(name)
            _write_json(output/'extraction.json', dict(status='running', restored=restored))
            if not remaining:
                break
    result = dict(status='complete', restored=restored, missing=sorted(ALLOWLIST-restored.keys()))
    _write_json(output/'extraction.json', result)
    return result


def _peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == 'darwin' else 1024*value


def authorized_sample_ids(split):
    names = ('calibration', 'heldout', 'confirm', 'report')
    ids = split['sample_ids']
    if len(ids) != 223 or len(set(ids)) != len(ids):
        raise ValueError('Require 223 original distinct sample IDs')
    indices = [index for name in names for index in split[name]]
    if ([len(split[name]) for name in names] != [23, 20, 20, 160]
            or any(type(index) is not int for index in indices)
            or sorted(indices) != list(range(len(ids)))):
        raise ValueError('Original calibration, validation and excluded partitions differ')
    return {name: tuple(ids[index] for index in split[name]) for name in names[:2]}


def load_indexed_text(path, offsets, requested, *, allowed):
    """Seek exactly the authorized records of a file with a trusted byte index."""
    requested = tuple(requested)
    if len(set(requested)) != len(requested) or not set(requested) <= set(allowed):
        raise ValueError('Sample ID is outside the authorized calibration and heldout splits')
    if offsets is None or not all(sample in offsets for sample in requested):
        raise ValueError('A complete trusted byte index is required before opening the sample file')
    spans = [offsets[sample] for sample in requested]
    if any(len(span) != 2 or any(type(x) is not int for x in span)
           or span[0] < 0 or not 0 < span[1] <= 1024*1024 for span in spans):
        raise ValueError('Invalid indexed sample span')
    ordered = sorted(spans)
    if any(a+size > b for (a, size), (b, _) in zip(ordered, ordered[1:])):
        raise ValueError('Indexed sample spans overlap')
    texts = []
    with Path(path).open('rb', buffering=0) as stream:
        for sample, (offset, length) in zip(requested, spans):
            stream.seek(offset)
            record = json.loads(stream.read(length))
            if record.get('sample_id') != sample or not isinstance(record.get('text'), str):
                raise ValueError('Indexed sample identity or text is invalid')
            texts.append(record['text'])
    return texts


def validate_token_layout(attention_mask, sel):
    import numpy as np

    if attention_mask.ndim != 2 or attention_mask.shape[1] != 32 or sel.shape != attention_mask.shape:
        raise ValueError('The original token interface requires 32 positions')
    length = attention_mask.sum(axis=1)
    positions = np.arange(32)
    if (not (length > 0).all()
            or not np.array_equal(attention_mask, positions < length[:, None])
            or not np.array_equal(sel, positions == length[:, None]-1)):
        raise ValueError('Original attention mask and last-token selector contract failed')


def metadata(output):
    from ..dsl.parser import parse
    from ..models.mapped_info import inspect_component_weight_headers
    from .qwen_layered_structure import split_program

    output = Path(output)
    info = json.loads((output/MODEL/'model_info.json').read_text())
    graph = json.loads((output/MODEL/'graph/graph.json').read_text())
    config = json.loads((output/TOKENIZER/'config.json').read_text())
    shapes = inspect_component_weight_headers(output/MODEL)
    names = ('inputs_embeds', 'attention_mask', 'sel')
    input_shapes = ((1, 32, 896), (1, 32), (1, 32))
    input_info = tuple((row['name'], tuple(row['shape'])) for row in info['inputs'])
    tensors = {name: tuple(shape) for name, shape, _ in graph['tensors']}
    embedding = 'original.model.embed_tokens.weight'
    head = graph['nodes'][-1]
    if (input_info != tuple(zip(names, input_shapes))
            or tuple(tensors[name] for name in graph['inputs']) != input_shapes
            or [tensors[name] for name in graph['outputs']] != [(1, 1, 151936)]
            or head[1] != 'linear' or head[4].get('weight') != embedding
            or info['sequence']['length'] != 32 or info['sequence']['padding_side'] != 'right'
            or config['hidden_size'] != 896 or config['vocab_size'] != 151936
            or config['num_hidden_layers'] != 24 or len(shapes) != 559
            or shapes.get(embedding) != (151936, 896)):
        raise ValueError('Stored Qwen graph, model metadata or weight shapes do not match the specification')
    splits = authorized_sample_ids(info['split'])
    cross = json.loads((output/CROSS_IMPORT/'worker/model_info/model_info.json').read_text())
    if (cross['task'] != info['task'] or cross['sequence']['length'] != info['sequence']['length']
            or authorized_sample_ids(cross['split']) != splits):
        raise ValueError('Cross-import task, sequence or authorized split differs')
    original = next((name for name in (PRIMARY_SOURCE, BACKUP_SOURCE) if (output/name).is_file()), None)
    if original is None:
        raise ValueError('No permitted full Qwen PT-DSL member was recovered')
    program = parse((output/original).read_text())
    partition = split_program(program, shapes)
    peak = _peak_rss_bytes()
    if peak >= 100*1024**2:
        raise ValueError(f'Pure metadata RSS exceeded its limit: {peak} bytes')
    return partition, dict(status='ok', source_member=original, npy_headers=len(shapes),
                           zip_mode='ZIP_STORED', weight_payloads_read=0,
                           tied_embedding_weight=embedding, cross_import_metadata_matches=True,
                           input_shapes=input_shapes, output_shape=[1, 1, 151936],
                           layers=len(partition.layers), head_ops=[op.kind for op in program.ops[-3:]],
                           partitions=dict(calibration=23, heldout=20, confirm=20, report=160),
                           peak_rss_bytes=peak, authorized_ids=splits)


def check_sample_sources(root, authorized):
    """Use only recorded byte indexes, with the original split fixed in metadata."""
    root = Path(root)
    checked = []
    ids = (*authorized['calibration'], *authorized['heldout'])
    for member in SAMPLE_PROVENANCE[1:]:
        path = root/member
        if not path.is_file():
            checked.append(dict(member=member, status='missing'))
            continue
        indexed = json.loads(path.read_text())
        relative = indexed.get('indexed_jsonl')
        offsets = indexed.get('byte_index')
        if not (isinstance(relative, str) and Path(relative).name == relative and isinstance(offsets, dict)
                and all(identifier in offsets for identifier in ids) and (path.parent/relative).is_file()):
            checked.append(dict(member=member, status='no_complete_selectable_index',
                                source_row_count=len(indexed.get('source_rows', []))))
            continue
        return dict(status='indexed', member=member, path=path.parent/relative,
                    offsets=offsets, authorized=authorized)
    return dict(status='S3-QWEN-SAMPLE-SOURCE-GAP', selection_verified=False,
                required=dict(calibration=23, heldout=20), sources=checked, sample_reads=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    if args.metadata_only:
        try:
            _, result = metadata(args.output)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result = dict(status='S3-QWEN-ASSET-MISMATCH', error=str(exc), peak_rss_bytes=_peak_rss_bytes())
        _write_json(args.output/'metadata.json', result)
        print(json.dumps({key: value for key, value in result.items() if key != 'authorized_ids'}))
        return 0 if result['status'] == 'ok' else 1
    result = recover_archive(args.archive, args.output, manifest=args.manifest)
    print(json.dumps(dict(restored=len(result['restored']), missing=result['missing'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
