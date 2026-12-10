"""Sample-specific ideal output sensitivities for the fixed Poseidon GPU graph."""

from dataclasses import dataclass
from math import isqrt

import numpy as np

if __package__:
    from .poseidon_gpu_fixture import AGENT_ATOL, AGENT_RTOL
else:
    from poseidon_gpu_fixture import AGENT_ATOL, AGENT_RTOL


class SensitivityUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class IdealSensitivity:
    influence: dict
    output_coordinates: int
    peak_vector_bytes: int
    dc_influence: dict | None = None
    cancellable_dc: dict | None = None


def _accumulate_boot_dc(node_id, gradient, magnitude, l1, dc_influence, cancellable_dc):
    dc_abs = abs(float(np.sum(gradient)))
    linf = float(np.max(magnitude))
    reducible = max(0.0, dc_abs-max(0.0, 2.0*linf-l1))
    dc_influence[node_id] = max(dc_influence.get(node_id, 0.0), dc_abs)
    cancellable_dc[node_id] = max(cancellable_dc.get(node_id, 0.0), reducible)


def ideal_sensitivity(recorded, packed_inputs, output_slots, *, checkpoint):
    """Retain scalar L1 adjoints for live graph values and at most 16 seeds.

    Each seed is one logical output coordinate. The retained scalar is the
    maximum derivative L1 norm divided by that output's real tolerance,
    evaluated on the unchanged ideal program with bootstrap as identity.
    """
    slots = recorded.slots
    inputs = [np.asarray(row, dtype=np.float64) for row in packed_inputs]
    if len(inputs) != len(recorded._inputs) or any(
            row.shape != (1, slots) or not np.isfinite(row).all() for row in inputs):
        raise ValueError('Sensitivity requires one finite packed input sample')
    outputs = [item.nid for item in recorded._outputs]
    coordinates = tuple(output_slots)
    if not 1 <= len(coordinates) <= 16 or len(set(coordinates)) != len(coordinates) or any(
            not 0 <= output < len(outputs) or not 0 <= slot < slots for output, slot in coordinates):
        raise ValueError('Sensitivity needs up to 16 unique active output coordinates')

    nodes = recorded.nodes
    constants = {node.id: 1.0 if node.data is None else node.data
                 for node in nodes if node.kind == 'constant'}
    products = {node.id for node in nodes if node.kind == 'mul' and node.args[1] not in constants}
    required = {arg for nid in products for arg in nodes[nid].args}
    last_use = {}
    for node in nodes:
        for arg in node.args:
            last_use[arg] = node.id
    last_use.update((nid, len(nodes)) for nid in outputs)
    live = {-i-1: row[0] for i, row in enumerate(inputs)}
    primals = {nid: live[nid] for nid in required if nid < 0}
    vector_bytes = slots * np.dtype(np.float64).itemsize
    vector_limit = (256 * 2**20) // vector_bytes
    peak = len(live) + len(primals)

    def check_vectors(count):
        nonlocal peak
        peak = max(peak, count)
        if peak > vector_limit:
            raise SensitivityUnavailable('Ideal sensitivity exceeds its working vector allowance')

    try:
        with np.errstate(over='raise', invalid='raise'):
            for node in nodes:
                checkpoint()
                if node.kind == 'constant':
                    continue
                values = [constants[arg] if arg in constants else live[arg] for arg in node.args]
                if node.kind == 'mul':
                    value = values[0] * values[1]
                elif node.kind == 'add':
                    value = values[0] + values[1]
                elif node.kind == 'rotate':
                    value = np.roll(values[0], -node.attrs['offset'][0])
                elif node.kind == 'negate':
                    value = -values[0]
                elif node.kind == 'bootstrap':
                    value = values[0]
                else:
                    raise ValueError(f'Unsupported ideal GPU operation {node.kind}')
                if node.id in required:
                    primals[node.id] = value
                if node.id in last_use:
                    live[node.id] = value
                for arg in node.args:
                    if last_use[arg] == node.id:
                        live.pop(arg, None)
                check_vectors(len(live) + len(primals))
            seeds = [(outputs[o], slot, AGENT_ATOL + AGENT_RTOL*abs(float(live[outputs[o]][slot])))
                     for o, slot in coordinates]
            live.clear()
            influence, dc_influence, cancellable_dc = {}, {}, {}
            for output, slot, tolerance in seeds:
                seed = np.zeros(slots, dtype=np.float64)
                seed[slot] = 1.0 / tolerance
                adjoints = {output: seed}

                def accumulate(arg, delta):
                    if arg < 0 or arg in constants or not np.any(delta):
                        return
                    if arg in adjoints:
                        adjoints[arg] += delta
                    else:
                        adjoints[arg] = delta.copy()
                    check_vectors(len(primals) + len(adjoints))

                for node in reversed(nodes):
                    checkpoint()
                    gradient = adjoints.pop(node.id, None)
                    if gradient is None:
                        continue
                    magnitude = np.abs(gradient)
                    l1 = float(np.sum(magnitude))
                    influence[node.id] = max(influence.get(node.id, 0.0), l1)
                    if node.kind == 'bootstrap':
                        _accumulate_boot_dc(node.id, gradient, magnitude, l1, dc_influence, cancellable_dc)
                    del magnitude
                    first = node.args[0]
                    if node.kind == 'add':
                        accumulate(first, gradient)
                        accumulate(node.args[1], gradient)
                    elif node.kind == 'mul':
                        second = node.args[1]
                        if node.id in products:
                            accumulate(first, gradient * primals[second])
                            accumulate(second, gradient * primals[first])
                        else:
                            accumulate(first, gradient * constants[second])
                    elif node.kind == 'rotate':
                        accumulate(first, np.roll(gradient, node.attrs['offset'][0]))
                    elif node.kind == 'negate':
                        accumulate(first, -gradient)
                    else:  # ideal bootstrap
                        accumulate(first, gradient)
    except FloatingPointError as exc:
        raise SensitivityUnavailable('Nonfinite ideal arithmetic in sensitivity replay') from exc
    return IdealSensitivity(influence, len(seeds), peak * vector_bytes, dc_influence, cancellable_dc)


def checkpointed_ideal_sensitivity(recorded, packed_inputs, output_slots, *, checkpoint,
                                   checkpoint_stride=None, max_vector_bytes=512 * 2**20):
    """Recompute segment-local primals for up to 64 independent output adjoints."""
    slots, nodes = recorded.slots, recorded.nodes
    outputs = [item.nid for item in recorded._outputs]
    coordinates = tuple(output_slots)
    if not 1<=len(coordinates)<=64 or len(set(coordinates))!=len(coordinates) or any(
            not 0<=out<len(outputs) or not 0<=slot<slots for out,slot in coordinates):
        raise ValueError('Sensitivity needs 1..64 unique active output coordinates')
    if checkpoint_stride is None:
        checkpoint_stride = max(1,isqrt(len(nodes)))
    if type(checkpoint_stride) is not int or checkpoint_stride<1 or max_vector_bytes<1:
        raise ValueError('Expected a positive checkpoint stride and working byte limit')
    vector_bytes = slots*np.dtype(np.float64).itemsize
    vector_limit = max_vector_bytes//vector_bytes
    saved_count = peak = 0

    def check_vectors(count):
        nonlocal peak
        peak = max(peak,count)
        if count>vector_limit:
            raise SensitivityUnavailable('Checkpointed sensitivity exceeds its working vector allowance')

    check_vectors(len(packed_inputs))
    inputs = [np.asarray(row,dtype=np.float64) for row in packed_inputs]
    if len(inputs)!=len(recorded._inputs) or any(row.shape!=(1,slots) or not np.isfinite(row).all() for row in inputs):
        raise ValueError('Sensitivity requires one finite packed input sample')
    constants = {node.id:1. if node.data is None else node.data for node in nodes if node.kind=='constant'}
    last_use = {arg:index for index,node in enumerate(nodes) for arg in node.args if arg not in constants}
    last_use.update((output,len(nodes)) for output in outputs)
    positions = range(0,len(nodes),checkpoint_stride)
    boundaries = []
    required = []
    adjoints = {}

    def forward(start, stop, live, primals, keep=()):
        if primals is not None:
            primals.update((key,value) for key,value in live.items() if key in keep)
        local_count = len(primals) if primals is not None else 0
        check_vectors(len(inputs)+saved_count+len(live)+local_count+len(adjoints))
        for index in range(start,stop):
            checkpoint()
            node = nodes[index]
            if node.kind=='constant':
                continue
            args = [constants[arg] if arg in constants else live[arg] for arg in node.args]
            check_vectors(len(inputs)+saved_count+len(live)+local_count+len(adjoints)+1)
            if node.kind=='mul':
                value = args[0]*args[1]
            elif node.kind=='add':
                value = args[0]+args[1]
            elif node.kind=='rotate':
                value = np.roll(args[0],-node.attrs['offset'][0])
            elif node.kind=='negate':
                value = -args[0]
            elif node.kind=='bootstrap':
                value = args[0]
            else:
                raise ValueError(f'Unsupported ideal GPU operation {node.kind}')
            if node.id in keep:
                primals[node.id] = value
                local_count += 1
            if node.id in last_use:
                live[node.id] = value
            for arg in node.args:
                if last_use.get(arg)==index:
                    live.pop(arg,None)
            del args,value
            check_vectors(len(inputs)+saved_count+len(live)+local_count+len(adjoints))

    live = {-i-1:row[0] for i,row in enumerate(inputs) if -i-1 in last_use}
    influence, dc_influence, cancellable_dc = {}, {}, {}
    try:
        with np.errstate(over='raise',invalid='raise'):
            for start in positions:
                saved_count += len(live)
                check_vectors(len(inputs)+saved_count+len(live))
                boundaries.append(live.copy())
                stop = min(start+checkpoint_stride,len(nodes))
                required.append({arg for node in nodes[start:stop] if node.kind=='mul'
                                 and node.args[1] not in constants for arg in node.args if arg not in constants})
                forward(start,stop,live,None)
            seeds = [(outputs[out],slot,AGENT_ATOL+AGENT_RTOL*abs(float(live[outputs[out]][slot])))
                     for out,slot in coordinates]
            live.clear()
            for output,slot,tolerance in seeds:
                checkpoint()
                check_vectors(len(inputs)+saved_count+1)
                seed = np.zeros(slots,dtype=np.float64)
                seed[slot] = 1./tolerance
                adjoints = {output:seed} if output>=0 else {}
                del seed
                for number in reversed(range(len(boundaries))):
                    if not adjoints:
                        break
                    start = positions[number]
                    stop = min(start+checkpoint_stride,len(nodes))
                    primals = {}
                    forward(start,stop,boundaries[number].copy(),primals,required[number])
                    retained = len(inputs)+saved_count+len(primals)

                    def accumulate(arg,delta):
                        if arg<0 or arg in constants or not np.any(delta):
                            return
                        if arg in adjoints:
                            adjoints[arg] += delta
                        else:
                            check_vectors(retained+len(adjoints)+3)
                            adjoints[arg] = delta.copy()

                    for index in range(stop-1,start-1,-1):
                        checkpoint()
                        node = nodes[index]
                        gradient = adjoints.pop(node.id,None)
                        if gradient is None:
                            continue
                        check_vectors(retained+len(adjoints)+3)
                        magnitude = np.abs(gradient)
                        l1 = float(np.sum(magnitude))
                        influence[node.id] = max(influence.get(node.id, 0.0), l1)
                        if node.kind == 'bootstrap':
                            _accumulate_boot_dc(node.id, gradient, magnitude, l1, dc_influence, cancellable_dc)
                        del magnitude
                        first = node.args[0]
                        if node.kind=='add':
                            accumulate(first,gradient)
                            accumulate(node.args[1],gradient)
                        elif node.kind=='mul':
                            second = node.args[1]
                            if second in constants:
                                accumulate(first,gradient*constants[second])
                            else:
                                other = constants[first] if first in constants else primals[first]
                                accumulate(first,gradient*primals[second])
                                accumulate(second,gradient*other)
                        elif node.kind=='rotate':
                            accumulate(first,np.roll(gradient,node.attrs['offset'][0]))
                        elif node.kind=='negate':
                            accumulate(first,-gradient)
                        else:
                            accumulate(first,gradient)
                    del primals,gradient
    except FloatingPointError as exc:
        raise SensitivityUnavailable('Nonfinite ideal arithmetic in sensitivity replay') from exc
    return IdealSensitivity(influence, len(seeds), peak*vector_bytes, dc_influence, cancellable_dc)


@dataclass(frozen=True)
class BootSiteGradients:
    activations: dict
    references: np.ndarray
    seed_gradients: np.ndarray
    peak_vector_bytes: int


class _IdealBootGraph:
    """The ideal CKKS operations, with liveness shared by calibration replays."""

    def __init__(self, recorded, output_slots):
        self.slots = recorded.slots
        self.input_count = len(recorded._inputs)
        self.nodes = recorded.nodes
        outputs = [item.nid for item in recorded._outputs]
        self.coordinates = tuple((outputs[output], slot) for output, slot in output_slots)
        self.constants = {node.id: 1. if node.data is None else node.data
                          for node in self.nodes if node.kind == 'constant'}
        self.last_use = {arg: index for index, node in enumerate(self.nodes)
                         for arg in node.args if arg not in self.constants}
        self.last_use.update((output, len(self.nodes)) for output, _ in self.coordinates)

    def bind(self, packed_inputs):
        inputs = [np.asarray(row, dtype=np.float64) for row in packed_inputs]
        if (len(inputs) != self.input_count or any(row.shape != (1, self.slots)
                or not np.isfinite(row).all() for row in inputs)):
            raise ValueError('Sensitivity requires one finite packed input sample')
        return {-index-1: row[0] for index, row in enumerate(inputs) if -index-1 in self.last_use}

    def forward(self, live, start, stop, *, checkpoint, boot=None, primals=None, keep=(),
                check_vectors=None):
        constants, last_use = self.constants, self.last_use
        if primals is not None:
            primals.update((key, value) for key, value in live.items() if key in keep)
        for index in range(start, stop):
            if index % 256 == 0:
                checkpoint()
            node = self.nodes[index]
            if node.kind == 'constant':
                continue
            first = node.args[0]
            x = constants[first] if first in constants else live[first]
            if node.kind in ('mul', 'add'):
                second = node.args[1]
                y = constants[second] if second in constants else live[second]
                value = x*y if node.kind == 'mul' else x+y
            elif node.kind == 'rotate':
                step = node.attrs['offset'][0] % self.slots
                value = x
                if step:
                    split = self.slots-step
                    value = np.empty_like(x)
                    value[..., :split] = x[..., step:]
                    value[..., split:] = x[..., :step]
            elif node.kind == 'negate':
                value = -x
            elif node.kind == 'bootstrap':
                value = x if boot is None else boot(node.id, x)
            else:
                raise ValueError(f'Unsupported ideal GPU operation {node.kind}')
            if primals is not None and node.id in keep:
                primals[node.id] = value
            if node.id in last_use:
                live[node.id] = value
            for arg in node.args:
                if last_use.get(arg) == index:
                    live.pop(arg, None)
            if check_vectors is not None:
                check_vectors(len(live)+(len(primals) if primals is not None else 0)+3)
        checkpoint()

    def references(self, live):
        return np.stack([live[output][..., slot] for output, slot in self.coordinates], axis=-1)


def boot_site_statistics(recorded, packed_inputs, *, checkpoint):
    graph = _IdealBootGraph(recorded, ())
    stats = {}

    def observe(site, value):
        stats[site] = (float(np.max(np.abs(value))), float(value.mean()))
        return value

    with np.errstate(over='raise', invalid='raise'):
        graph.forward(graph.bind(packed_inputs), 0, len(graph.nodes), checkpoint=checkpoint, boot=observe)
    return stats


def checkpointed_boot_site_gradients(recorded, packed_inputs, output_slots, boot_sites, *, checkpoint,
                                     checkpoint_stride=None, max_vector_bytes=512 * 2**20):
    """Return raw per-slot derivatives for additive residuals at ideal Boot outputs."""
    coordinates, sites = tuple(output_slots), tuple(boot_sites)
    slots, nodes = recorded.slots, recorded.nodes
    if (not 1 <= len(coordinates) <= 64 or len(set(coordinates)) != len(coordinates)
            or any(not 0 <= out < len(recorded._outputs) or not 0 <= slot < slots
                   for out, slot in coordinates)
            or not sites or len(set(sites)) != len(sites)
            or not set(sites) <= {node.id for node in nodes if node.kind == 'bootstrap'}):
        raise ValueError('Expected distinct Boot sites and 1..64 distinct physical output coordinates')
    stride = checkpoint_stride if checkpoint_stride is not None else max(1, isqrt(len(nodes)))
    if type(stride) is not int or stride < 1 or max_vector_bytes < 1:
        raise ValueError('Expected a positive checkpoint stride and working byte limit')

    graph = _IdealBootGraph(recorded, coordinates)
    positions = {site: index for index, site in enumerate(sites)}
    base_count = len(packed_inputs) + len(sites)*len(coordinates)
    saved = peak = 0

    def check_vectors(count):
        nonlocal peak
        size = (base_count+saved+len(activations)+count)*slots*8
        if size > max_vector_bytes:
            raise SensitivityUnavailable('Boot gradients exceed their working vector allowance')
        peak = max(peak, size)

    activations = {}
    check_vectors(0)
    gradients = np.zeros((len(sites), len(coordinates), slots))
    cuts = list(range(0, len(nodes), stride)) + [len(nodes)]
    boundaries, requirements = [], []
    live = graph.bind(packed_inputs)

    def capture(site, value):
        if site in positions:
            activations[site] = value.copy()
        return value

    with np.errstate(over='raise', invalid='raise'):
        for start, stop in zip(cuts, cuts[1:]):
            check_vectors(2*len(live))
            saved += len(live)
            boundaries.append(live.copy())
            requirements.append({arg for node in nodes[start:stop] if node.kind == 'mul'
                                 and not any(value in graph.constants for value in node.args)
                                 for arg in node.args})
            graph.forward(live, start, stop, checkpoint=checkpoint, boot=capture,
                          check_vectors=check_vectors)
        references = graph.references(live)
        live.clear()
        adjoints = [{} for _ in coordinates]
        number_live = 0
        for cut in range(len(boundaries)-1, -1, -1):
            checkpoint()
            start, stop = cuts[cut:cut+2]
            primals = {}
            graph.forward(boundaries[cut].copy(), start, stop, checkpoint=checkpoint,
                          primals=primals, keep=requirements[cut],
                          check_vectors=lambda count: check_vectors(count+number_live))
            saved -= len(boundaries[cut])
            boundaries[cut].clear()
            retained = len(primals)

            for seed, values in enumerate(adjoints):
                target, slot = graph.coordinates[seed]

                def accumulate(arg, delta):
                    nonlocal number_live
                    if arg < 0 or arg in graph.constants:
                        return
                    if arg in values:
                        values[arg] += delta
                    elif np.any(delta):
                        check_vectors(retained+number_live+4)
                        values[arg] = delta.copy()
                        number_live += 1

                for index in range(stop-1, start-1, -1):
                    if index % 256 == 0:
                        checkpoint()
                    node = nodes[index]
                    gradient = values.pop(node.id, None)
                    if gradient is not None:
                        number_live -= 1
                    if node.id == target:
                        if gradient is None:
                            check_vectors(retained+number_live+4)
                            gradient = np.zeros(slots)
                        gradient[slot] += 1.
                    if gradient is None:
                        continue
                    check_vectors(retained+number_live+4)
                    first = node.args[0]
                    if node.kind == 'add':
                        accumulate(first, gradient)
                        accumulate(node.args[1], gradient)
                    elif node.kind == 'mul':
                        second = node.args[1]
                        if first in graph.constants:
                            accumulate(second, gradient*graph.constants[first])
                        elif second in graph.constants:
                            accumulate(first, gradient*graph.constants[second])
                        else:
                            accumulate(first, gradient*primals[second])
                            accumulate(second, gradient*primals[first])
                    elif node.kind == 'rotate':
                        accumulate(first, np.roll(gradient, node.attrs['offset'][0]))
                    elif node.kind == 'negate':
                        accumulate(first, -gradient)
                    else:
                        if node.id in positions:
                            gradients[positions[node.id], seed] = gradient
                        accumulate(first, gradient)
            del primals
    return BootSiteGradients(activations, references, gradients, peak)
