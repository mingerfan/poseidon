"""Read the existing model format using independent read-only member mappings."""

from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import struct
import zipfile


def load_mapped_info(directory):
    from .info import ModelInfo
    from ..intake.graph import Graph, Node, TensorInfo
    from ..intake.core_ops import CORE_OPS
    from ..experiments.qwen_embedding_validation import map_stored_array
    directory=Path(directory)
    info_path=directory if directory.is_file() else directory/'model_info.json'
    record=json.loads(info_path.read_text())
    if record['graph'] is None:
        raise ValueError('Mapped model information requires the original saved graph')
    graph_dir=info_path.parent/record['graph']
    graph_record=json.loads((graph_dir/'graph.json').read_text())
    archive_path=graph_dir/'weights.npz'
    with zipfile.ZipFile(archive_path) as archive:
        entries=archive.infolist()
    if len({item.filename for item in entries}) != len(entries) or any(not item.filename.endswith('.npy') for item in entries):
        raise ValueError('The saved weight archive requires unique NPY member names')
    weights,metadata={},[]
    for item in entries:
        value,observation=map_stored_array(archive_path,item.filename,_entry=item)
        weights[item.filename[:-4]]=value
        metadata.append(observation)
    nodes=[]
    for node_id,op,inputs,outputs,attrs,source in graph_record['nodes']:
        for key,value in list(attrs.items()):
            if CORE_OPS[op]['attrs'].get(key) in ('tuple','pair'):attrs[key]=tuple(value)
        nodes.append(Node(node_id,op,inputs,outputs,attrs,source))
    tensors={name:TensorInfo(name,tuple(shape),kind) for name,shape,kind in graph_record['tensors']}
    graph=Graph(graph_record['name'],nodes,tensors,weights,graph_record['inputs'],graph_record['outputs'])
    if 'intake' in record['source']:graph.intake_stats=record['source']['intake']
    record['graph']=graph
    info=ModelInfo(**record)
    info.mapped_weights=dict(members=len(metadata),logical_weight_bytes=sum(item['tensor_bytes'] for item in metadata),
        direct_readonly_mapping=True,full_tensor_copies=0,integrity_checks=0,entries=metadata)
    return info


def _component_archive(directory):
    directory = Path(directory)
    metadata = json.loads((directory/'model_info.json').read_text())
    graph = metadata.get('graph')
    if not isinstance(graph, str) or Path(graph).name != graph:
        raise ValueError('A local saved graph is required for component weights')
    return directory/graph/'weights.npz'


def _stored_entries(path):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
    members = {}
    for entry in entries:
        name = entry.filename
        if (not name.endswith('.npy') or name[:-4] in members
                or entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1
                or entry.file_size != entry.compress_size):
            raise ValueError('Component weights require unique unencrypted ZIP_STORED NPY members')
        members[name[:-4]] = entry
    return members


def inspect_component_weight_headers(model_info_dir):
    """Read the ZIP directory and NPY headers without mapping or reading tensors."""
    import numpy as np

    path = _component_archive(model_info_dir)
    members = _stored_entries(path)
    size = path.stat().st_size
    shapes = {}
    with path.open('rb') as stream:
        for name, entry in members.items():
            stream.seek(entry.header_offset)
            local = stream.read(30)
            if len(local) != 30 or local[:4] != b'PK\x03\x04':
                raise ValueError(f'Incomplete local ZIP metadata for {name}')
            filename_length, extra_length = struct.unpack_from('<HH', local, 26)
            start = entry.header_offset + 30 + filename_length + extra_length
            stream.seek(start)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f'Unsupported NPY version for {name}')
            end = stream.tell() + math.prod(shape)*dtype.itemsize
            if dtype != np.dtype('<f8') or end-start != entry.file_size or end > size:
                raise ValueError(f'Original NPY metadata is inconsistent for {name}')
            shapes[name] = shape
    return shapes


@contextmanager
def load_component_mapped_weights(model_info_dir, segment):
    """Expose only the referenced arrays for the lifetime of one component."""
    from ..dsl.typecheck import referenced_weights
    from ..experiments.qwen_embedding_validation import map_stored_array

    path = _component_archive(model_info_dir)
    entries = _stored_entries(path)
    names = referenced_weights(segment.program)
    if not names <= entries.keys():
        raise ValueError(f'Missing component members: {sorted(names-entries.keys())}')
    expected = dict(segment.weight_shapes)
    if expected.keys() != names:
        raise ValueError('Component source and declared weight shapes differ')
    weights = {}
    mappings = []
    try:
        for name in sorted(names):
            value, _ = map_stored_array(path, entries[name].filename, _entry=entries[name])
            mappings.append(value._mmap)
            if value.shape != tuple(expected[name]) or value.flags.writeable:
                raise ValueError(f'Mapped component weight differs from typed input: {name}')
            weights[name] = value
        yield weights
    finally:
        weights.clear()
        for mapping in mappings:
            mapping.close()
        gc.collect()
