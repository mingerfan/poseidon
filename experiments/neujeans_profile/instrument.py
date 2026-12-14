"""Add diagnostic probes to the isolated source snapshot (the production tree is read-only)."""
from pathlib import Path
import re

def instrument(tree):
    def repl(file, old, new, count=1):
        p=tree/file
        s=p.read_text()
        assert s.count(old)==count,(file,old,s.count(old),count)
        p.write_text(s.replace(old,new))
    def at(file, signature, code):
        p=tree/file
        s=p.read_text()
        assert s.count(signature)==1,(file,signature,s.count(signature))
        i=s.index('{',s.index(signature))+1
        p.write_text(s[:i]+'\n    '+code+'\n'+s[i:])
    def after(file, text, code):
        repl(file,text,text+'\n    '+code)
    def before(file, text, code):
        repl(file,text,code+'\n    '+text)
    base="src/poseidon/"
    e=base+"evaluator/evaluator_ckks_base.cpp"
    h=base+"key/cpu_hoist.cpp"
    b=base+"key/keyswitch_bv.cpp"
    hybrid=base+"key/keyswitch_hybrid.cpp"
    cpu=base+"key/cpu_hybrid.h"
    r=base+"basics/util/rns.cpp"
    qp=base+"util/rns_tool_qp.cpp"
    g=base+"basics/util/galois.cpp"
    p=base+"basics/util/polyarithsmallmod.cpp"
    nt=base+"basics/util/ntt.cpp"
    for fn,ct,metric in [
        ("add_inplace","ciph1","ct_add"),("sub","ciph1","ct_sub"),
        ("add_plain_inplace","ciph","pt_add"),("multiply_plain_inplace","ciph","pt_mul"),
        ("relinearize","ciph","relin"),("rescale_inplace","ciph","rescale"),
        ("conjugate","ciph","conjugate")]:
        at(e,"void EvaluatorCkksBase::"+fn+"(",f"nj::Guard guard; nj::ctx.level={ct}.level(); nj::add(nj::{metric});")
    at(e,"void EvaluatorCkksBase::rotate(", "nj::Guard guard; nj::ctx.level=ciph.level(); if(step) nj::add(nj::rot_direct);")
    at(e,"void EvaluatorCkksBase::multiply_plain_accumulate(",'''nj::Guard guard; nj::ctx.level=ciph.level(); nj::add(nj::pt_mac_calls);
    if(accumulator.is_valid()){nj::add(nj::pt_mul);nj::add(nj::pt_acc_add);}''')
    at(e,"void EvaluatorCkksBase::multiply_const_accumulate(",'''nj::Guard guard; nj::ctx.level=ciph.level();nj::add(nj::scalar_mul);
    if(accumulator.is_valid())nj::add(nj::scalar_acc_add);''')
    at(e,"void EvaluatorCkksBase::multiply(",'''nj::Guard guard; nj::ctx.square_requested=(&ciph1==&ciph2);''')
    at(e,"void EvaluatorCkksBase::ckks_multiply(",'''nj::Guard guard;nj::ctx.level=ciph1.level();
    nj::add((nj::ctx.square_requested || &ciph1==&ciph2)?nj::square:nj::ct_mul);''')
    at(e,'void EvaluatorCkksBase::drop_modulus(const Ciphertext &ciph, Ciphertext &result,\n                                     parms_id_type','nj::Guard guard; nj::ctx.level=ciph.level(); if(ciph.parms_id()!=parms_id) nj::add(nj::drop);')
    for file,fn in [(h,'hoist_decompose_modup_ntt'),(h,'keyswitch_multsum_no_moddown')]:
        at(file,'void '+fn+'(', 'nj::Guard guard; nj::ctx.level='+('source.level();nj::add(nj::hoist_prepare);' if fn.startswith('hoist') else 'hoisted.q_count-1;'))
    after(h,'hoisted.dnum = rns->decomp_count();','nj::add(nj::digits_prepared,hoisted.dnum); nj::maxval(nj::prepared_digits_max_B,8*n*(q+p)*hoisted.dnum);')
    after(h,'workspace.product.resize(lazy ? 4*(q+p)*n : n);','''nj::ks(true,n,q,p,hoisted.dnum);nj::add(nj::rot_batch);
    nj::maxval(nj::hoist_workspace_max_B,workspace.allocated_bytes());
    if(lazy){
      const auto k=2*n*(q+p), d=hoisted.dnum;
      nj::add(nj::lazy_mul_coeff,k*d);nj::add(nj::lazy_acc_coeff,k*(d-1));
      nj::io(16*k*d+16*k*(d-1)+16*k,16*k*d+8*k);
    }''')
    after(hybrid,'auto decomp_count = rns_qp->decomp_count();','nj::Guard guard; nj::ctx.level=base_q_size-1; nj::ks(false,coeff_count,base_q_size,base_p_size,decomp_count);')
    after(b,'size_t decomp_modulus_size = context_data.coeff_modulus().size();','''nj::Guard guard; nj::ctx.level=decomp_modulus_size-1;
    const auto q=decomp_modulus_size, k=2*coeff_count*(q+1);
    nj::ks(false,coeff_count,q,1,q); nj::add(nj::lazy_mul_coeff,k*q);nj::add(nj::lazy_acc_coeff,k*q);
    nj::io(k*q*32+k*16,k*q*16+k*8);
    nj::add(nj::base_single_residues,coeff_count*q*q); nj::add(nj::base_reduce_component,2);''')
    at(cpu,'inline void mod_up_digit(', 'nj::add(nj::base_extend_digit);')
    before(cpu,'const auto &p_converter = *part.obase_p_conv();','''const auto cols=rns.base_q()->size()-width+rns.base_p()->size();
    nj::add(nj::base_matrix_calls);nj::add(nj::base_terms,n*width*cols);
    nj::add(nj::rns_mul_coeff,n*width*(1+cols));nj::add(nj::rns_add_coeff,n*(width-1)*cols);
    nj::io(8*n*width*(1+cols),8*n*(width+cols));''')
    before(cpu,'if (width == 1)','if(width==1)nj::add(nj::base_single_residues,n*(rns.base_q()->size()+rns.base_p()->size()-1));')
    after(cpu,'const auto n = q_ntt.poly_modulus_degree();','''nj::add(nj::rns_mul_coeff,n*rns.base_q()->size());nj::add(nj::rns_add_coeff,n*rns.base_q()->size());
    nj::io(16*n*rns.base_q()->size(),16*n*rns.base_q()->size());''')
    at(qp,'void RNSToolQP::mod_down_centered(','''nj::add(nj::base_reduce_component);
    const auto q=base_q_->size(),p=base_p_->size(),n=coeff_count_;
    nj::add(nj::rns_mul_coeff,n*q);nj::add(nj::rns_add_coeff,n*q);
    nj::io(8*n*(p+p+q*(p+2)),8*n*(p+1+q));''')
    before(qp,'for(std::size_t i=0;i<q_size;++i)','nj::add(nj::rns_add_coeff,q_size*std::count(negative.get(),negative.get()+coeff_count_,std::uint64_t(1)));')
    at(r,'void BaseConverter::fast_convert_array(','''const auto n=in.poly_modulus_degree(),a=ibase_.size(),b=obase_.size();
    nj::add(nj::base_matrix_calls);nj::add(nj::base_terms,n*a*b);
    unsigned norm=0;for(unsigned i=0;i<a;++i)norm+=(ibase_.inv_punctured_prod_mod_base_array()[i].operand!=1);
    nj::add(nj::rns_mul_coeff,n*(a*b+norm));nj::add(nj::rns_add_coeff,n*b*(a-1));
    nj::io(8*n*a*(1+b),8*n*(a+b));''')
    # Full transforms enter the lazy implementation in this non-HEXL CPU library.
    for prefix,metric in [('','ntt'),('inverse_','intt')]:
        at(nt,'void '+prefix+'ntt_negacyclic_harvey_lazy(',f'''const auto logn=tables.coeff_count_power();const auto n=nj::U(1)<<logn;
    nj::add(nj::{metric});nj::add(nj::butterfly,(n/2)*logn);nj::io(8*n*logn,8*n*logn);''')
        at(nt,'void '+prefix+'ntt_negacyclic_harvey(','''const auto words=nj::U(1)<<tables.coeff_count_power();
    nj::add(nj::ntt_normalize,words);nj::io(8*words,8*words);''')
    for fn,metric,inputs in [('dyadic_product_coeffmod','poly_mul_coeff',2),('multiply_poly_scalar_coeffmod','poly_mul_coeff',1),
                              ('add_poly_coeffmod','poly_add_coeff',2),('sub_poly_coeffmod','poly_sub_coeff',2),
                              ('add_poly_scalar_coeffmod','poly_add_coeff',1),('sub_poly_scalar_coeffmod','poly_sub_coeff',1)]:
        at(p,'void '+fn+'(',f'nj::add(nj::{metric},coeff_count);nj::io({8*inputs}*coeff_count,8*coeff_count);')
    at(g,'void GaloisTool::apply_galois_ntt(', 'nj::add(nj::galois_limb); nj::io(8*coeff_count_,8*coeff_count_);')
    for v in ['MT','ST']:
        at(base+'basics/util/mempool.cpp','MemoryPoolItem *MemoryPoolHead'+v+'::get()', 'nj::loan(item_byte_count_);')
    repl(base+'basics/util/mempool.h','inline void add(MemoryPoolItem *new_first) noexcept override\n    {','inline void add(MemoryPoolItem *new_first) noexcept override\n    {\n        nj::loan(-static_cast<std::int64_t>(item_byte_count_));',2)
    # Context travels across all three worker dispatchers used by inference.
    for f in [h,e,'Trident/resnet20/parallel_utils.h']:
        repl(f,'std::launch::async, [&, w] {','std::launch::async, [&, w, audit_ctx=nj::ctx] { nj::ctx=audit_ctx;')
    coreh=base+'ckks_encoder.h'
    before(coreh,'// values_size is guaranteed to be no bigger than slots_', '''nj::Guard guard; nj::ctx.level=coeff_modulus_size-1;nj::add(nj::encode_vec);
        nj::add(nj::encoded_B,8*coeff_count*coeff_modulus_size);''')
    for fn in ['void CKKSEncoder::encode_internal(double value','void CKKSEncoder::encode_internal(int64_t value']:
        at(base+'ckks_encoder.cpp',fn,'nj::add(nj::encode_scalar);')
    # Application scopes exclude plain reference and decryption from inference operators.
    a='Trident/resnet_neujeans_q19/'
    net=a+'network.cpp'; eng=a+'engine.cpp'; tail=a+'functional_tail.cpp'
    before(net,'auto runtime = make_runtime(log_n);','nj::begin("setup.context");')
    before(net,'auto weights = load_weights();','nj::end(); nj::begin("setup.weights_matrices");')
    before(net,'network.build_keys(log);','nj::end(); nj::begin("setup.evalkeys");')
    after(net,'network.build_keys(log);','nj::end();')
    before(net,'auto value = fn();','nj::begin(label.c_str());')
    after(net,'auto value = fn();','nj::end();')
    before(net,'auto grids = encrypt_stem(pixels','nj::begin("input_encode_encrypt");')
    after(net,'auto grids = encrypt_stem(pixels, stem_layout, runtime_, engine_);','nj::end();')
    after(net,'engine_.workers(), runtime_.galois_keys);','''auto bytes=[](const KSwitchKeys &keys){nj::U v=0;for(const auto &row:keys.data())for(const auto &key:row){
        const auto &ct=key.data();v+=8ULL*ct.size()*ct.poly_modulus_degree()*(ct[0].rns_num_q()+ct[0].rns_num_p());}return v;};
    nj::add(nj::galois_key_B,bytes(runtime_.galois_keys));nj::add(nj::relin_key_B,bytes(runtime_.relin_keys));''')
    before(eng,'gen_linear_transform_bsgs(result.data()[0]', 'nj::add(nj::weight_matrix_B,8ULL*p.degree()*(level+1)*raw.size());')
    before(eng,'low.scale() = params.scale();','nj::add(nj::bias_B,8ULL*params.degree());')
    after(eng,'context.parameters_literal()->scale(), bias_);','nj::add(nj::bias_B,8*bias_.coeff_count());')
    before(tail,'gen_linear_transform_bsgs(c2s_.data()[j]', 'nj::add(nj::weight_matrix_B,8ULL*params.degree()*(top-j+1)*raw[j].size());')
    before(tail,'auto ephemeral = encapsulation_.to_ephemeral(value);','nj::Guard guard;nj::ctx.phase=nj::ephemeral;nj::ctx.level=0;nj::add(nj::bootstrap);nj::add(nj::encap);')
    before(tail,'raiser.mod_raise(ephemeral, raised);','nj::ctx.phase=nj::modraise;nj::add(nj::raise);')
    before(tail,'raised = encapsulation_.to_main(raised);','nj::ctx.phase=nj::return_switch; nj::ctx.level=raised.level();')
    before(tail,'worker.dft.evaluate(raised, c2s_, value, keys);','nj::ctx.phase=nj::c2s1;')
    before(tail,'Ct conjugate;','nj::ctx.phase=nj::c2s_real;nj::ctx.level=value.level();')
    before(tail,'worker.dft.evaluate_polynomial(carrier_', 'nj::ctx.phase=nj::carrier;')
    before(tail,'eval.multiply_relin_dynamic(value, value, value, relin);','nj::ctx.phase=static_cast<nj::Phase>(nj::square1+j);nj::ctx.level=value.level();')
    before(tail,'worker.dft.evaluate_polynomial(harmonic,','nj::ctx.phase=nj::harmonic;nj::ctx.level=value.level();')
    after(tail,'worker.dft.evaluate_polynomial(harmonic, value, value, scale_, relin);','nj::ctx.phase=nj::final_real;nj::ctx.level=value.level();')
    after('Trident/resnet20/parallel_dft.cpp','for (const auto &matrix : matrices.data()) {','''nj::Guard guard; nj::ctx.level=current.level();if(nj::ctx.phase==nj::c2s1)
      nj::ctx.phase=static_cast<nj::Phase>(nj::c2s1+(matrices.data().front().level-matrix.level));''')
    for pre in ['resnet18_859','resnet50_868']:
        f='Trident/'+pre+'/sparse_encapsulation.cpp'
        txt=(tree/f).read_text()
        k=re.search(r'return_key_\s*=\s*generator.create_switch_key\(sparse,\s*main\);',txt).group()
        after(f,k,'''nj::U total=0;for(const auto &row:return_key_.data())for(const auto &key:row){const auto &v=key.data();total+=8ULL*v.size()*n*(v[0].rns_num_q()+v[0].rns_num_p());}
    nj::add(nj::return_key_B,total);nj::add(nj::encap_key_B,16ULL*n*low_keys_.size());''')
        # q0 gadget reads two key components per digit per ciphertext.
        at(f,'Ciphertext SparseEncapsulation::to_ephemeral(', 'nj::add(nj::key_read_B,16ULL*input.poly_modulus_degree()*low_keys_.size());')
    # Include substantial explicit copy/zero passes without turning word-size
    # CRT helper calls into billions of profiler calls.
    u=base+'basics/util/uintcore.h'
    before(u,'std::copy_n(value, uint64_count, result);','if(uint64_count>=256){nj::add(nj::bulk_copy_B,8*uint64_count);nj::io(8*uint64_count,8*uint64_count);}')
    before(u,'std::fill_n(result, uint64_count, std::uint64_t(0));','if(uint64_count>=256){nj::add(nj::bulk_zero_B,8*uint64_count);nj::io(0,8*uint64_count);}')
    dyn=base+'basics/dynarray.h'
    for op,size in [('std::copy(copy.cbegin(), copy.cend(), begin());','copy.size()'),
                    ('std::copy_n(cbegin(), copy_size, new_data.get());','copy_size'),
                    ('std::copy(cbegin(), cend(), new_data.get());','size_'),
                    ('std::copy(assign.cbegin(), assign.cend(), begin());','assign.size()')]:
        before(dyn,op,f'if({size}*sizeof(T)>=2048){{nj::add(nj::bulk_copy_B,{size}*sizeof(T));nj::io({size}*sizeof(T),{size}*sizeof(T));}}')
    before(eng,'for (unsigned stage = skip; stage < stages; ++stage)', '''const auto butterflies=nj::U(v.size()/2)*(stages-skip);
    nj::add(nj::fft_complex_butterfly,butterflies);nj::io(32*butterflies,32*butterflies);''')
    before(eng,'auto dst = column.begin() + j * b.slice;', 'nj::add(nj::weight_complex_mac,b.slice);nj::io(32ULL*b.slice,16ULL*b.slice);')
    before(coreh,'fft_handler_.transform_from_rev(conj_values.get()', '''const auto fp_bf=nj::U(n/2)*logn;nj::add(nj::fft_complex_butterfly,fp_bf);
        nj::io(32*fp_bf,32*fp_bf);''')
    after(e,'const bool initialize = !accumulator.is_valid();','''const auto words=nj::U(ciph.size())*degree*moduli.size();
    nj::add(nj::other_mul_coeff,words);if(!initialize)nj::add(nj::other_add_coeff,words);nj::io((initialize?8:16)*words,8*words);''')
    before(base+'advance/bootstrapper.cpp','const std::uint64_t q0 = modulus[0].value();\n        std::vector<std::uint64_t> minus_q0','''const auto count=nj::U(coeff_cipher.size())*degree*coeff_modulus_size;
        nj::add(nj::raise_residues,count);nj::io(count*8,count*8);''')
    # Multiword CRT composition in centered ModDown. The multiprecision
    # word ops are separate from single-prime modular multiplication.
    at(r,'void RNSBase::compose_array(','''if(size_>1){nj::add(nj::crt_compose_words,count*size_*size_);
        nj::add(nj::rns_mul_coeff,count*size_);}''')
    # One reduction correction plus one residue subtraction in each remaining limb.
    at(r,'void RNSTool::divide_and_round_q_last_ntt_inplace(','''auto words=coeff_count_*(base_q_->size()-1);
    nj::add(nj::other_add_coeff,2*words);nj::io(24*words,16*words);''')
    after(b,'nj::add(nj::base_single_residues,coeff_count*q*q); nj::add(nj::base_reduce_component,2);','nj::add(nj::base_extend_digit,q);')
    # The low-q gadget and ring extension both do bulk reads and writes
    # outside the arithmetic kernels.
    for pre in ['resnet18_859','resnet50_868']:
        f='Trident/'+pre+'/sparse_encapsulation.cpp'
        at(f,'Ciphertext SparseEncapsulation::to_ephemeral(','''const auto total_words=nj::U(input.poly_modulus_degree())*low_keys_.size();
        nj::io(8*total_words,16*total_words);''')
    fixture=a+'test_pipeline.cpp'
    after(fixture,'std::cout << std::unitbuf;','nj::begin("fixture");')
    before(fixture,'std::cout << "PASS "', 'nj::end();')
