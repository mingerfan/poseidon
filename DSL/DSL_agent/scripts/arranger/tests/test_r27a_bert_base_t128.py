"""Directed tests for R27a layouts, constant recording and A800 verdicts."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.dsl.parser import parse
from arranger.dsl.typecheck import check
from arranger.experiments import r27a_bert_base_t128_eval as ev
from arranger.kernels import transformer as tr
from arranger.kernels.layout import (
    MultiTokenLayout, layout_from_record, layout_record, pack_sequence, unpack_sequence,
)
from test_r26a_bert_base_t128 import _wave


HEADER = '@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)'
RSQRT = dict(fn='rsqrt', method='remez', domain=(.02, .60), deg=15, fit='relative')


def _source(arm, length=128, width=256):
    cipher = f'Cipher[1,{length},{width}]'
    params = f'x: {cipher}' + (f', res: {cipher}' if arm != ev.ARM_LINEAR else '')
    lines = [HEADER, f'def case_{arm}({params}):', '    h = pack(x, layout="token")']
    if arm == ev.ARM_LINEAR:
        lines.extend(('    p = linear(h, w=W["w"], b=W["b"], algo="bsgs")', '    return p'))
    else:
        lines.append('    r = pack(res, layout="token")')
        if arm == ev.ARM_O_LN1:
            lines.extend(('    p = linear(h, w=W["w"], b=W["b"], algo="bsgs")', '    z = add(p, r)'))
        else:
            lines.append('    z = add(h, r)')
        lines.append('    y = layernorm(z, w=W["g"], b=W["bias"], eps=1e-12, rsqrt_method="remez", '
                     'rsqrt_domain=(.02,.60), rsqrt_deg=15, rsqrt_fit="relative")')
        lines.append('    return y')
    return '\n'.join((*lines, ''))


class R27aTests(unittest.TestCase):
    def test_t1_pack_records_and_typecheck(self):
        for n, length, width, stride in ((128, 8, 16, 16), (128, 11, 35, 16), (128, 3, 5, 32)):
            layout = MultiTokenLayout(n, length, width, stride, feature_major=True)
            value = _wave((length,width), 17)
            packed = pack_sequence(value, layout)
            np.testing.assert_array_equal(unpack_sequence(packed, layout), value)
            for i, vector in enumerate(packed):
                inactive = np.ones(n, dtype=bool)
                inactive[layout.slot_indices(i)] = False
                self.assertTrue(np.all(vector[inactive] == 0.0))
            self.assertEqual(layout_from_record(layout_record(layout)), layout)
            self.assertNotIn('feature_major', layout_record(MultiTokenLayout(n, length, width, stride)))
        source = '''@fhe.program(slots=1024)
def valid(x: Cipher[1,4,8]):
    a0 = pack(x, layout="multi_feature", gap=16)
    b0 = linear(a0, w=W["w"])
    c0 = add(a0, b0)
    d0 = act(c0, fn="gelu", method="cheb", deg=7, domain=(-2.,2.))
    e0 = layernorm(d0, eps=1e-12, rsqrt_method="remez", rsqrt_domain=(0.1,4.), rsqrt_deg=15)
    f0 = rmsnorm(e0, w=W["g"], eps=1e-12, rsqrt_method="remez", rsqrt_domain=(0.1,4.), rsqrt_deg=15)
    return f0
'''
        valid = check(parse(source), {'w': (8,8),'g': (8,)})
        self.assertTrue(valid.ok, valid.diags)
        attention = source.split('    b0 =')[0] + '    b0 = matmul(a0, a0, transpose_b=True, heads=2, kv_heads=2)\n    return b0\n'
        self.assertIn('E_LAYOUT_MISMATCH', [d.code for d in check(parse(attention), {}).diags])

    def test_t2_exact_kernels_and_counts(self):
        for length, width, output, stride in ((8,16,16,16),(5,7,12,16),(7,23,6,16),(17,23,35,16)):
            with self.subTest(length=length,width=width,output=output):
                layout = MultiTokenLayout(128,length,width,stride,feature_major=True)
                x = _wave((length,width),13) + .2
                w = _wave((output,width),11)
                bias = _wave((output,),9)
                def operands():
                    backend = MockBackend(layout.n)
                    backend.bind(pack_sequence(x,layout))
                    return backend, [backend.input(i) for i in range(len(layout.blocks))]
                backend, values = operands()
                y, target = tr.linear(backend,values,layout,w,bias)
                np.testing.assert_allclose(unpack_sequence([v.value for v in y],target), x@w.T+bias, atol=1e-12, rtol=0)
                for rms in (False,True):
                    backend, values = operands()
                    gamma = np.linspace(.6,1.1,width)
                    beta = _wave((width,),7)
                    y, target = tr.normalize(backend,values,layout,gamma,beta,1e-4,RSQRT,rms=rms,exact=True)
                    centered = x if rms else x-x.mean(axis=1,keepdims=True)
                    expected = centered / np.sqrt((centered**2).mean(axis=1,keepdims=True)+1e-4)*gamma+beta
                    np.testing.assert_allclose(unpack_sequence([v.value for v in y],target), expected, atol=1e-12,rtol=0)
        for arm, target in ev.COUNTS.items():
            with self.subTest(arm=arm):
                b=CountBackend(ev.SLOTS)
                layout=MultiTokenLayout(ev.SLOTS,128,768,256,feature_major=True)
                xs=[b.input(i) for i in range(3)]
                if arm != ev.ARM_LN2:
                    size=1024 if arm == ev.ARM_FFN else 768
                    xs, layout=tr.linear(b,xs,layout,np.full((size,768),.23),np.full(size,.9))
                if arm in (ev.ARM_O_LN1,ev.ARM_LN2):
                    xs, layout=tr.normalize(b,xs,layout,np.full(768,.8),np.full(768,.1),1e-12,RSQRT)
                if arm == ev.ARM_FFN:
                    xs=tr.activation(b,xs,layout,dict(fn='gelu',method='cheb',deg=63,domain=(-8.,10.)))
                    xs, layout=tr.linear(b,xs,layout,np.full((768,1024),.11),None)
                stats=b.stats()
                self.assertEqual((stats['counts']['mul_cp'],stats['counts']['rot'],
                                  len({step%ev.SLOTS for step in stats['rot_steps']}-{0})),target)

    def test_t3_repeat_constants(self):
        from arranger.plan import _RepeatConst, _PeriodicConst, _compact_constant, _apply_const_op, _constant_period
        from arranger.plan import _extract_recorded_tape, _FastRecord
        from arranger.plan import _recorded_value
        values=np.repeat([0.,-.0,3.,-7.],128)
        repeat=_compact_constant(values,len(values))
        self.assertIsInstance(repeat,_RepeatConst)
        self.assertEqual(repeat.repeat,128)
        self.assertGreaterEqual(values.nbytes/repeat.values.nbytes,64)
        self.assertFalse(repeat.values.flags.writeable)
        periodic=np.tile([1.,5.,-.0,4.],128)
        tiled=_compact_constant(periodic,len(periodic))
        self.assertIsInstance(tiled,_PeriodicConst)
        second=np.repeat([1.,-2.,5.,.3,-4.,8.,0.,6.],64)
        other=_compact_constant(second,len(second))
        for function in (np.add,np.subtract,np.multiply):
            for a,b,x,y in ((repeat,second,values,second),(second,repeat,second,values),
                            (repeat,other,values,second),(other,repeat,second,values),
                            (repeat,tiled,values,periodic),(tiled,repeat,periodic,values)):
                expected=function(x,y)
                for out in (None,np.empty_like(expected)):
                    actual=_apply_const_op(function,a,b,out)
                    np.testing.assert_array_equal(actual,expected)
                    np.testing.assert_array_equal(np.signbit(actual),np.signbit(expected))
        self.assertEqual(_constant_period(repeat,len(values)),_constant_period(values,len(values)))
        self.assertTrue(np.array_equal(np.signbit((-repeat).values),np.signbit(-repeat.values)))
        layout=MultiTokenLayout(128,8,16,16,feature_major=True)
        x = _wave((8,16), 17)
        w = _wave((16,16), 13)
        packed = pack_sequence(x,layout)
        graph=_FastRecord(128)
        y,_=tr.linear(graph,[graph.input(0)],layout,w,None)
        graph.output(y)
        tape=_extract_recorded_tape(graph)
        mock=MockBackend(128)
        mock.bind(packed)
        expected=tr.linear(mock,[mock.input(0)],layout,w,None)[0][0].value
        live={-1: packed[0]}
        for nid,kind,args,shift in tape.tape:
            live[nid]=_recorded_value(kind,args,shift,tape.constants,live)
        np.testing.assert_array_equal(live[tape.output_nids[0]],expected)

    def test_t4_zero_boot_layout_export_and_rebind(self):
        from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
        from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
        from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _rebind_ideal_tape
        from arranger.experiments.r26a_bert_base_t128_eval import _freeze
        from arranger.export.gpu import PoseidonGpuProfile, repack_program
        from arranger.export.template_reuse import capture_package_template, rebind_compiled_template
        from arranger.lower import pack_inputs
        from arranger.transformer_tensor import run
        from test_r19f_xavg_int_atten import bind_runtime_plan

        x=_wave((1,128,256),37)*.8
        res=_wave(x.shape,31)
        linear=dict(w=_wave((256,256),17)*.01,b=_wave((256,),19)*.01)
        norm=dict(g=np.linspace(.9,1.1,256),bias=_wave((256,),23)*.1)
        options=ev.TEMPLATE
        for arm, weights, sample in ((ev.ARM_LINEAR,linear,dict(x=x)), (ev.ARM_LN2,norm,dict(x=x,res=res)),
                                     (ev.ARM_O_LN1,dict(linear,**norm),dict(x=x,res=res))):
            with self.subTest(arm=arm), TemporaryDirectory() as directory:
                root=Path(directory)
                source,program,table=_freeze(_source(arm))
                base=repack_program(source,weights,table,root/'source',scale_mode='s2c_q50p25',
                                    token_layout='multi_feature',calibration_inputs=sample)
                deployed=parse((base/'program.ptdsl').read_text())
                self.assertEqual(deployed.ops[0].attrs['layout'],'multi_feature')
                self.assertEqual(ev.read(base/'config/refresh_plan.json')['boots'],0)
                original,=(base.parent/'weights').glob('*.npz')
                changed={key:value*.9 for key,value in weights.items()}
                target_weights=root/'target.npz'
                np.savez(target_weights,**changed)
                trace=root/'trace'
                proc=subprocess.run([sys.executable,'-B',str(base/'trace_model.py'),'--weights',str(original),
                                     '--output-dir',str(trace),'--rotation-policy','direct',
                                     '--s2c-lazy-rescale','--s2c-alap-levels'],capture_output=True,text=True)
                self.assertEqual(proc.returncode,0,proc.stderr)
                target=ev.build_rebind_package(base,source,table,root/'target',feature_major=True)
                captured=capture_package_template(base,original,**options)
                target_tape=capture_package_template(target,target_weights,**options)
                self.assertEqual(captured['structure_signature'],target_tape['structure_signature'])
                self.assertEqual(captured['earth_boots'],[])
                mlir=trace/'trace_model.mlir.gz'
                compiled=root/'test.runtime-plan.json'
                compiled.write_text(json.dumps(bind_runtime_plan(mlir,root/'lowered.mlir',PoseidonGpuProfile('s2c_q50p25'))))
                rebound=rebind_compiled_template(compiled,captured['structure_signature'],target,target_weights,
                                                 root/'rebound',audit=True,**options)
                self.assertEqual(rebound['structure_signature'],target_tape['structure_signature'])
                tape=_rebind_ideal_tape(_trace_instructions(mlir),captured['encode_payloads'],target_tape['encode_payloads'])
                rows=[row[0] for row in pack_inputs(deployed,[sample[p.name] for p in deployed.params])]
                actual,boots=_replay_trace(tape,rows)
                expected=run(program,changed,sample,point_evaluator=_table_evaluator(table))[0]
                layout=MultiTokenLayout(32768,128,256,256,feature_major=True)
                np.testing.assert_allclose(unpack_sequence(actual,layout),expected,atol=1e-12,rtol=0)
                self.assertFalse(boots)

    def test_t5_five_arm_verdict(self):
        from arranger.experiments.r26b_bert_base_t128_eval import _compare_verdict

        arms, selected = {}, {}
        for arm, wall in zip(ev.ARMS,(5300.,350.,420.,850.,190.),strict=True):
            boots=ev.BOOT_COUNTS[arm]
            selected[arm]=dict(graph=(boots,1,1,1,4,boots),encodes=10,template_signature='frozen')
            arms[arm]={}
            for i,(name,_,_) in enumerate(ev.INSTANCES[arm]):
                compile_meta=dict(bundle_id=f'{arm}-{name}',hecate_opt_invocations=int(i==0),boot_count=boots,
                                  encode_count=10)
                compile_meta.update(dict(total_compile_and_audit_s=12.) if i==0 else
                                    dict(rebind_and_audit_wall_s=2.,structure_signature='frozen',boot_contract_match=True))
                sample=dict(native_boot_instructions=boots,host_boot_instructions=0,rotation_keys=4,
                            secret_key_assisted_refresh=False,boot_trace_passed=True,online_execution_ms=wall,
                            allocated_peak_bytes=2**30,max_abs_imag=.00001,rel_max_imag=.00001,
                            original_tolerance_passed=arm==ev.ARM_LINEAR,
                            **dict.fromkeys(ev.L2,.000001),**dict.fromkeys(ev.COSINE,.99999))
                arms[arm][name]=dict(compilation=compile_meta,runs={tag:dict(sample) for tag in ev.REP4_TAGS})
        verdict=ev.stage_verdict(arms,selected,'relin_rescale')
        self.assertEqual(verdict['status'],'R27A_A800_COMPLETE')
        self.assertEqual((verdict['samples'],verdict['native_boots'],verdict['zero_compile_rebindings']),(48,200,7))
        self.assertEqual(verdict['original_tolerance_passed_count'],12)
        self.assertEqual(verdict['formal_security'],'NOT_MET')
        modified=deepcopy(arms)
        for row in modified[ev.ARM_CORE_ATTN]['layer_0']['runs'].values():
            row['online_execution_ms']=5600.
        self.assertEqual(ev.stage_verdict(modified,selected,'relin_rescale')['status'],'R27A_A800_COMPLETE_PARTIAL')
        self.assertEqual(ev.stage_verdict(modified,selected,'rescale_only')['status'],'R27A_A800_COMPLETE')
        for row in modified[ev.ARM_CORE_ATTN]['layer_0']['runs'].values():
            row['online_execution_ms']=7600.
        self.assertFalse(ev.stage_verdict(modified,selected,'rescale_only')['comparison']['r27a']['passed'])
        for key,value in (('hecate_opt_invocations',1),('bundle_id',arms[ev.ARM_LINEAR]['l0_q']['compilation']['bundle_id'])):
            modified=deepcopy(arms)
            modified[ev.ARM_LINEAR]['l0_k']['compilation'][key]=value
            with self.assertRaises(ValueError):
                ev.stage_verdict(modified,selected,'relin_rescale')
        revised=deepcopy(verdict)
        revised['comparison']['r27a']['speedup_vs_r26a'] += 1e-15
        self.assertTrue(_compare_verdict(revised,verdict))
        revised['comparison']['r27a']['speedup_vs_r26a'] += 1e-9
        self.assertFalse(_compare_verdict(revised,verdict))
        self.assertFalse(_compare_verdict(dict(verdict,native_boots=201),verdict))

    def test_t6_lazy_import_and_two_stage_probe(self):
        source=f'''import sys, {ev.__name__}
assert not {{'torch','transformers','arranger.export.gpu','arranger.transformer_tensor'}} & sys.modules.keys()
'''
        subprocess.run([sys.executable,'-B','-c',source],check=True)
        for command in ('mac','a800','verify_a800'):
            result=subprocess.run([sys.executable,'-B','-m',ev.__name__,command],capture_output=True)
            self.assertEqual(result.returncode,2)
        with TemporaryDirectory() as directory:
            for i,(code,fail,mode) in enumerate(((0,False,'relin_rescale'),(0,True,'rescale_only'),
                                               (1,False,'rescale_only'),(None,False,'rescale_only'))):
                with patch.object(ev.subprocess,'run',return_value=subprocess.CompletedProcess([],code)) as run:
                    if code is None:
                        run.side_effect=subprocess.TimeoutExpired('hecate-opt',30)
                    def confirm(_):
                        if fail:
                            raise ValueError('rejected by the runner')
                        return {'boot_trace_passed': True}
                    result=ev._probe_3poly(Path('hecate-opt'),Path(directory)/str(i),confirm)
                    self.assertEqual(run.call_args.kwargs['timeout'],30)
                    self.assertEqual(result['mode'],mode)
                    self.assertEqual(result['runner_pass'],mode=='relin_rescale')
                    self.assertEqual(result['timed_out'],code is None)
                    if mode=='rescale_only':
                        self.assertTrue(result['fallback_reason'])


if __name__ == '__main__':
    unittest.main()
