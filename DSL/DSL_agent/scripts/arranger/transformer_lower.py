"""Dispatch the U4 packed operations without changing the older CNN path."""

from types import SimpleNamespace
import numpy as np

from .config import LINEAR_TALL_MIN_RATIO
from .kernels import transformer as tr
from .kernels.cnn import DifferenceLayout
from .kernels.layout import (FlatLayout, MultiFlatLayout, MultiTokenLayout, TokenLayout, ScoreLayout,
                             MULTI_SEQUENCE_LAYOUTS, SEQUENCE_LAYOUTS, layout_blocks,
                             KernelError, pack_sequence, unpack_sequence)


SEQUENCE = SEQUENCE_LAYOUTS
POINT_OPS = frozenset(('layernorm', 'rmsnorm', 'softmax'))


def uses_transformer(program):
    return any(op.kind in POINT_OPS | {'matmul', 'shuffle', 'select'} or
               op.kind == 'pack' and op.attrs['layout'] in ('token', 'score', 'multi_token', 'multi_score', 'multi_feature')
               for op in program.ops)


def roll_pairs(ops, consumers, *, rectangular_packs=None):
    """Mark both ends of a single-use layout transition, without changing the IR."""
    layouts, producers, flags = {}, {}, {}
    for node in ops:
        source, rectangular = layouts.get(node.inputs[0], (None, False))
        output = node.outputs[0]
        if node.kind == 'pack':
            source = node.attrs['layout']
            rectangular = rectangular_packs is None or output in rectangular_packs
        elif node.kind == 'matmul' and node.attrs['transpose_b'] is False:
            source, rectangular = layouts.get(node.inputs[1], (None, False))
        elif node.kind == 'relayout':
            target = node.attrs['layout']
            linear = None
            if rectangular and (source, target) == ('multi_feature', 'multi_token'):
                before = producers.get(node.inputs[0])
                if before is not None and before.kind == 'linear' and len(consumers[node.inputs[0]]) == 1:
                    linear, flag = before, '__roll_out__'
            elif rectangular and (source, target) == ('multi_token', 'multi_feature'):
                uses = consumers.get(output, ())
                if len(uses) == 1 and uses[0].kind == 'linear':
                    linear, flag = uses[0], '__roll_in__'
            if linear is not None:
                flags.setdefault(linear.outputs[0], {})[flag] = True
                flags[output] = {'__roll_absorbed__': True}
            source = target
        layouts[output] = source, rectangular
        producers[output] = node
    return flags


def dispatch(op, env, weights, b, *, exact=False, observer=None, consumers=None):
    a = op.attrs
    value, layout = env[op.inputs[0]]
    xs = tr.values(value, layout)
    weight = lambda key: None if a.get(key) is None else weights[a[key].name]
    observations = {}

    def observe(name, item, lay, attrs, mask=None):
        if observer is None or not hasattr(item, 'value'):
            return
        data = item.value[..., :lay.size]
        active = None if mask is None else mask.value[..., :lay.size] != 0
        sample_event = getattr(observer, 'sample_event', None)
        if sample_event is not None:
            sample_event(op.id, name, data, active)
        if mask is not None:
            data = data[active]
        observations.setdefault(name, [attrs, []])[1].append(np.asarray(data).reshape(-1))

    if observer is not None and hasattr(observer, 'inverse_event'):
        def inverse_result(role, total, inverse):
            observer.inverse_event(op.id, role, total.value[..., :1], inverse.value[..., :1])
        observe.inverse_result = inverse_result

    if (op.kind in ('linear', 'relayout') and isinstance(layout, MultiTokenLayout)
            and layout.stride == 2 * layout.L and consumers):
        flags = roll_pairs(consumers.get('__ops__', ()), consumers)
        a = {**a, **flags.get(op.outputs[0], {})}
    if op.kind == 'linear':
        result = tr.linear(b, xs, layout, weight('w'), weight('b'),
                           algo=a['algo'], n1=a['n1'], tall_min_ratio=LINEAR_TALL_MIN_RATIO,
                           roll_in=a.get('__roll_in__', False), roll_out=a.get('__roll_out__', False))
    elif (op.kind == 'relayout' and isinstance(layout, MultiTokenLayout)
          and a['layout'] in ('multi_feature', 'multi_token')):
        if a['gap'] > 1 and a['gap'] != layout.stride:
            raise KernelError('relayout gap must match the input stride')
        result = tr.relayout_feature_token(b, xs, layout, target_feature_major=a['layout'] == 'multi_feature',
                                           roll_absorbed=a.get('__roll_absorbed__', False))
    elif op.kind == 'act':
        if observer is not None:
            data = unpack_sequence([x.value for x in xs], layout)
            sample_event = getattr(observer, 'sample_event', None)
            if sample_event is not None:
                sample_event(op.id, 'act', data, None)
            observer(op.inputs[0], SimpleNamespace(value=data),
                     DifferenceLayout(), ('exact',) if exact else tr.configuration(a))
        result = tr.activation(b, xs, layout, a, exact=exact), layout
    elif op.kind in ('layernorm', 'rmsnorm'):
        attrs = tr.approximation(a, 'rsqrt', 'rsqrt')
        result = tr.normalize(b, xs, layout, weight('w'), weight('b'), a['eps'], attrs,
                              rms=op.kind == 'rmsnorm', exact=exact,
                              observe=None if observer is None else
                              (lambda item, lay, cfg: observe('rsqrt', item, lay, cfg)))
    elif op.kind == 'softmax':
        mask, mask_layout = None, None
        if a['mask'] is not None:
            mask_value, mask_layout = env[a['mask'].name]
            mask = tr.values(mask_value, mask_layout)
        result = tr.softmax(b, xs, layout, tr.approximation(a, 'exp', 'exp'),
                            tr.approximation(a, 'inv', 'inv'), keep=a['keep'], mask=mask, mask_layout=mask_layout,
                            shift=a.get('shift', 0.0), inv_scale=a.get('inv_scale', 1.0),
                            steps=a.get('steps', 0),
                            row_scale=a.get('row_scale'),
                            step_inv=tr.approximation(a,'step_inv','inv') if a.get('steps',0) else None,
                            final_inv=tr.approximation(a,'final_inv','inv') if a.get('final_inv_method') else None,
                            exact=exact, observe=None if observer is None else observe)
    elif op.kind == 'matmul':
        other, other_layout = env[op.inputs[1]]
        keep = a.get('__keep__','all')
        if consumers:
            uses = consumers[op.outputs[0]]
            if len(uses) == 1 and uses[0].kind == 'softmax':
                keep = uses[0].attrs['keep']
            source = next((producer for producer in consumers.get('__ops__', ())
                           if producer.outputs[0] == op.inputs[0] and producer.kind == 'softmax'), None)
            if source is not None:
                keep = source.attrs['keep']
        result = tr.matmul(b, xs, layout, tr.values(other, other_layout), other_layout,
            transpose_b=a['transpose_b'], heads=a['heads'], kv_heads=a['kv_heads'], scale=a['scale'], keep=keep)
    elif op.kind == 'shuffle':
        result = tr.shuffle(b, xs, layout, a['index'], a['sign'])
    elif op.kind == 'select':
        other, other_layout = env[op.inputs[1]]
        result = tr.select(b, xs, layout, tr.values(other, other_layout), other_layout)
    elif op.kind in ('add', 'sub', 'mul', 'scale', 'bias'):
        if op.kind == 'scale':
            ys = [a['c']]*len(xs)
        elif op.kind == 'bias' or 'constant' in a:
            constant = weight('b' if op.kind == 'bias' else 'constant')
            if isinstance(layout, MULTI_SEQUENCE_LAYOUTS):
                shape = ((layout.L, layout.D) if hasattr(layout, 'D') else (layout.H, layout.L, layout.Lk))
                constant = np.broadcast_to(constant, (1, *shape))[0]
                ys = [b.const(row) for row in pack_sequence(constant, layout)]
            elif isinstance(layout, TokenLayout):
                constant = np.broadcast_to(constant, (1, layout.L, layout.D)).reshape(-1)
            elif isinstance(layout, ScoreLayout):
                constant = np.broadcast_to(constant, (1, layout.H, layout.L, layout.Lk)).transpose(0,2,1,3).reshape(-1)
            else:
                constant = np.broadcast_to(constant, (1, layout.size)).reshape(-1)
            if not isinstance(layout, MULTI_SEQUENCE_LAYOUTS):
                ys = []
                for lo, hi, block in layout_blocks(layout):
                    mask = np.zeros(b.slots); mask[:hi-lo] = constant[lo:hi]
                    ys.append(b.const(mask))
        else:
            other, other_layout = env[op.inputs[1]]
            if layout != other_layout:
                raise KernelError('elementwise operands require matching layouts')
            ys = tr.values(other, other_layout)
        fn = (lambda x,y:x+y) if op.kind in ('add', 'bias') else (lambda x,y:x-y) if op.kind == 'sub' else (lambda x,y:x*y)
        result = [fn(x, y) for x, y in zip(xs, ys)], layout
    elif op.kind == 'slice' and isinstance(layout, MultiTokenLayout):
        if layout.feature_major:
            raise KernelError('multi_feature does not support slice')
        if a['axis'] != 1 or a['step'] != 1:
            raise KernelError('only static token-position selection is supported')
        start, stop, step = slice(a['start'], a['end'], a['step']).indices(layout.L)
        if stop - start != 1:
            raise KernelError('multi-token slice currently supports single-token selection')
        if layout.feature_chunks > 1 and layout.stride != layout.n:
            raise KernelError('multi-chunk multi-token slice requires stride == n')
        group, local = divmod(start, layout.tokens_per_ct)
        pieces = []
        for chunk in range(layout.feature_chunks):
            ct = xs[group * layout.feature_chunks + chunk]
            if local:
                ct = ct.rotate(local * layout.stride)
            width = min(layout.stride, layout.D - chunk * layout.stride)
            pieces.append(ct * tr.plain(b, width))
        result = pieces, TokenLayout(layout.n, 1, layout.D)
    elif op.kind == 'slice' and isinstance(layout, TokenLayout):
        if a['axis'] != 1 or a['step'] != 1:
            raise KernelError('only static token-position selection is supported')
        start, stop, step = slice(a['start'], a['end'], a['step']).indices(layout.L)
        count = len(layout_blocks(layout.token))
        result = xs[start*count:stop*count], TokenLayout(layout.n, stop-start, layout.D)
    elif op.kind == 'flatten' and isinstance(layout, TokenLayout) and layout.L == 1:
        result = (xs if isinstance(layout.token, MultiFlatLayout) else xs[0]), layout.token
    elif op.kind == 'refresh':
        result = value, layout
    else:
        raise KernelError(f'暂不支持 token operation {op.kind}')
    if observer is not None:
        for name, (attrs, arrays) in observations.items():
            data = np.concatenate(arrays).reshape(1, -1)
            observer(op.outputs[0]+'::'+name, SimpleNamespace(value=data), DifferenceLayout(),
                     ('exact',) if exact else tr.configuration(attrs))
    value, layout = result
    if isinstance(layout, (FlatLayout,)) and isinstance(value, list):
        value = value[0]
    return value, layout
