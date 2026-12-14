"""Definitions used in the human-readable report. Values in raw files remain unscaled."""
from collections import OrderedDict
metrics=OrderedDict()
def put(group,unit,rows,scale=1):
    for k,label in rows:
        metrics[k]=(group,label,unit,scale)
put('配置','个',[('q','Q 素数'),('p','P 素数'),('digits_top','顶层分解块'),('slots','物理槽 / 密文'),
                 ('galois_steps','初始化请求的不同 Galois 步长')])
put('配置','bit',[('qp','QP 名义位宽')])
put('运行','秒',[('infer_s','8线程密文推理'),('process_s','8线程进程总时间'),('setup_s','8线程初始化'),
                   ('input_s','8线程输入编码加密'),('bootstrap_s','8线程全部自举'),('other_s','8线程其余密文算子'),
                   ('one_s','1线程密文推理'),('one_process_s','1线程进程总时间'),('one_setup_s','1线程初始化'),
                   ('one_input_s','1线程输入编码加密'),('one_bootstrap_s','1线程全部自举'),('one_other_s','1线程其余密文算子')])
put('运行','倍',[('parallel_speedup','1线程耗时 / 8线程耗时')])
put('精度','绝对误差',[('err8','8线程最大 logit 误差'),('err1','1线程最大 logit 误差')])
put('模型','次',[('logical_mac','模型卷积与 FC 的明文等价 MAC'),('sites','自举站点'),('bootstrap','按密文实际自举')])
put('同态','次',[('rot','非零旋转总数'),('rot_direct','直接旋转'),('rot_batch','共享分解的非零输出旋转'),
    ('conjugate','共轭'),('ct_mul','密文×密文（异于平方）'),('square','密文平方'),('relin','重线性化'),
    ('pt_mul','密文×编码明文'),('scalar_mul','融合标量乘'),('pt_mac_calls','密文明文乘累加 API 调用'),
    ('ct_add','独立密文加'),('ct_sub','独立密文减'),('pt_add','加明文'),('pt_acc_add','明文乘累加中的加'),
    ('scalar_acc_add','标量乘累加中的加'),('rescale','实际丢一级的 rescale'),('drop','显式降模（改变参数 ID）'),
    ('encap','q0 稀疏密钥切换'),('raise','升模')])
put('密钥切换','次',[('ks','普通与 hoisted 密钥切换总数'),('ks_normal','普通密钥切换'),
    ('ks_hoisted','使用共享分解的切换'),('hoist_prepare','源密文共享分解'),
    ('digits_prepared','共享分解生成的 digit'),('digits_applied','切换遍历的有效 digit'),
    ('base_extend_digit','以 digit 为单位的扩基'),('base_reduce_component','按多项式分量的 QP→Q 降基'),
    ('base_matrix_calls','矩阵型 RNS 基转换'),('galois_limb','Galois 置换（单素数多项式）')])
put('底层算术','次',[('ntt','正向 NTT（单素数 N 点）'),('intt','逆向 NTT（单素数 N 点）'),
    ('butterfly','NTT/INTT radix-2 蝶形'),('ntt_normalize','完整 NTT/INTT 末尾系数归一化访问'),
    ('base_terms','矩阵型扩基点积乘积项'),
    ('base_single_residues','单源 limb→其他 limb 的系数转换'),('raise_residues','升模写入的系数残基'),
    ('crt_compose_words','CRT 重构多字乘积的 limb 项'),('poly_mul_coeff','逐系数多项式核乘法'),
    ('poly_addsub','逐系数多项式核加减'),('poly_add_coeff','逐系数多项式核加法'),('poly_sub_coeff','逐系数多项式核减法'),
    ('lazy_mul_coeff','宽累加核系数乘积'),('lazy_acc_coeff','宽累加核加法'),
    ('rns_mul_coeff','RNS 转换系数乘积'),('rns_add_coeff','RNS 转换系数加减'),
    ('other_mul_coeff','融合标量核直接系数乘积'),('other_add_coeff','融合标量与 rescale 内联系数加减'),
    ('mul_equiv','已覆盖核的系数乘积当量（含蝶形）'),('add_equiv','已覆盖核的系数加减当量（含蝶形）'),
    ('fft_complex_butterfly','编码与融合权重中的复数 FFT 蝶形'),('weight_complex_mac','实权重×复数响应累加'),
    ('encode_vec','向量明文编码次数'),('encode_scalar','标量明文编码次数')])
GiB=1024**3; TiB=1024**4
put('内存','GiB',[('rss_peak','8线程进程实测峰值 RSS'),('rss_one','1线程进程实测峰值 RSS'),
    ('rss_layer','计数进程层内 RSS 最大值（含首尾）'),('clean_sample_rss','计时进程层内 RSS 采样最大值'),('pool_start_B','阶段入口在借池字节'),
    ('pool_peak_B','阶段内同时在借池字节峰值'),('pool_extra','超过阶段入口的在借池峰值增量'),
    ('pool_end_B','阶段结束在借池字节'),('hoist_workspace_max_B','最大单个 hoist 工作区容量'),
    ('prepared_digits_max_B','最大单个已分解源的 digit 载荷'),('resident_keys','评估密钥常驻系数载荷'),
    ('galois_key_B','Galois 密钥常驻载荷'),('relin_key_B','重线性化密钥常驻载荷'),
    ('encap_key_B','q0 gadget 密钥常驻载荷'),('return_key_B','返回主密钥的切换密钥常驻载荷'),
    ('shared_matrix','初始化生成的可复用矩阵及偏置'),('weight_matrix_B','本阶段生成的编码矩阵载荷'),
    ('bias_B','本阶段生成的有效偏置载荷'),('encoded_B','本阶段向量编码输出字节'),
    ('ct_in_B','输入密文操作数接口载荷'),('ct_out_B','输出密文接口载荷')],GiB)
put('搬运','TiB',[('kernel_read_B','已覆盖计算核的逻辑读'),('kernel_write_B','已覆盖计算核的逻辑写'),
    ('traffic','已覆盖计算核的逻辑读写和'),('key_read_B','评估密钥活跃部分逻辑读取'),
    ('pt_operand_B','每次密文明文乘的明文操作数载荷'),('bulk_copy_B','已计数大块复制的有效字节'),
    ('bulk_zero_B','已计数大块清零字节'),('pool_borrow_B','累计从内存池借出的字节')],TiB)
he={k for k,v in metrics.items() if v[0]=='同态'}
arith={k for k,v in metrics.items() if v[0] in ('底层算术','密钥切换')}
memory={k for k,v in metrics.items() if v[0] in ('内存','搬运')}
peak_metrics={'rss_start_B','rss_end_B','rss_layer','clean_sample_rss','pool_peak_B','pool_start_B','pool_end_B',
              'pool_extra','hoist_workspace_max_B','prepared_digits_max_B','resident_keys','shared_matrix'}
def derived(v, n):
    v['rot']=v['rot_direct']+v['rot_batch']
    v['ks']=v['ks_normal']+v['ks_hoisted']
    v['poly_addsub']=v['poly_add_coeff']+v['poly_sub_coeff']
    v['traffic']=v['kernel_read_B']+v['kernel_write_B']
    # One twiddle product and two sum/difference coefficients per radix-2 butterfly.
    # The inverse scale in the last inverse butterfly is folded into the table/scale
    # depending on the implementation; the estimate excludes that correction.
    v['mul_equiv']=v['poly_mul_coeff']+v['rns_mul_coeff']+v['lazy_mul_coeff']+v['other_mul_coeff']+v['butterfly']
    v['add_equiv']=v['poly_addsub']+v['rns_add_coeff']+v['lazy_acc_coeff']+v['other_add_coeff']+2*v['butterfly']
