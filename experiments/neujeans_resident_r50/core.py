"""Checked, copy-only transformations for the Poseidon CPU backend."""
from pathlib import Path

class Patch:
    def __init__(self,f):
        self.f=f
        if f.is_symlink():raise RuntimeError("never patch through a link: "+str(f))
        self.text=f.read_text()
    def sub(self,old,new,n=1):
        if self.text.count(old)!=n: raise ValueError((self.f,old,n,self.text.count(old)))
        self.text=self.text.replace(old,new)
    def after(self,key,extra,n=1): self.sub(key,key+extra,n)
    def before(self,key,extra,n=1): self.sub(key,extra+key,n)
    def at(self,key,extra):
        p=self.text.index('{',self.text.index(key))+1
        self.text=self.text[:p]+'\n'+extra+'\n'+self.text[p:]
    def span(self,a,b,new):
        i=self.text.index(a); j=self.text.index(b,i)
        self.text=self.text[:i]+new+self.text[j:]
    def save(self): self.f.write_text(self.text)

def instrument_core(root):
    def core(name):return Patch(root/'src/poseidon'/name)
    e=core('evaluator/evaluator_ckks_base.h')
    e.before('class EvaluatorCkksBase : public',r'''
// Unbounded offline bank with byte-exact coefficient and scale identities.
// Kept outside the evaluator so all parallel workers borrow the same objects.
const Plaintext& njr_cached(const CKKSEncoder&, parms_id_type, double, double);
const Plaintext& njr_cached(const CKKSEncoder&, parms_id_type, double, std::complex<double>);
const Plaintext& njr_cached(const CKKSEncoder&, parms_id_type, double, int64_t);
''')
    for s,op in [('scale','multiply_plain'),('ciph.scale()','add_plain')]:
        e.sub(f'encoder.encode(const_data, ciph.parms_id(), {s}, tmp);',
              f'const auto& frozen=njr_cached(encoder,ciph.parms_id(),{s},const_data);')
        e.sub(f'{op}(ciph, tmp, result);',f'{op}(ciph, frozen, result);')
    e.save()
    e=core('evaluator/evaluator_ckks_base.cpp')
    e.before('void EvaluatorCkksBase::multiply_const_direct',r'''
namespace {
std::map<std::string,Plaintext> njr_frozen;
std::mutex njr_mutex;
template<class T> const Plaintext& fetch_offline(const CKKSEncoder& enc,parms_id_type id,double scale,T value,char type){
    std::string key(1,type);
    auto append=[&](const auto& x){key.append(reinterpret_cast<const char*>(&x),sizeof(x));};
    append(id); append(scale); append(value);
    auto& bank=njr_frozen;
    if(njr::online) {
        auto const& frozen=bank;
        auto i=frozen.find(key);
        if(i==frozen.end())throw std::logic_error("missing offline coefficient at "+njr::stage+"/"+njr::phase);
        return i->second;
    }
    std::lock_guard<std::mutex> lock(njr_mutex);
    auto [it,inserted]=bank.try_emplace(key);
    if(inserted){
        auto &p=it->second;
        if constexpr(std::is_same_v<T,int64_t>)enc.encode(value,id,p);
        else enc.encode(value,id,scale,p);
        if(njr::n){
            auto d=enc.context().crt_context()->get_context_data(id);
            const auto level=d->parms().q().size()-1;
            njr::plain(p,"poly",njr::stage+"."+njr::phase+"."+type+".L"+std::to_string(level),level,int(bank.size()-1));
        }
    }
    return it->second;
}
}
const Plaintext& njr_cached(const CKKSEncoder& e,parms_id_type id,double s,double v){return fetch_offline(e,id,s,v,'R');}
const Plaintext& njr_cached(const CKKSEncoder& e,parms_id_type id,double s,std::complex<double> v){return fetch_offline(e,id,s,v,'C');}
const Plaintext& njr_cached(const CKKSEncoder& e,parms_id_type id,double s,int64_t v){return fetch_offline(e,id,s,v,'I');}
''')
    e.sub('encoder.encode(const_data, ciph.parms_id(), tmp);\n    multiply_plain(ciph, tmp, result);','multiply_plain(ciph, njr_cached(encoder,ciph.parms_id(),1.,const_data), result);')
    e.span('    if(!polynomial_plain_cache_active_)','\n}\n\nvoid EvaluatorCkksBase::evaluate_polynomial_vector_from_power_basis_optimized',
           '    return njr_cached(encoder,parms_id,scale,coefficient);')
    e.sub('[&, w] { fn(w); }','[&, w, tag=njr::Context{}] { tag.restore(); fn(w); }')
    for method in ['multiply_plain_inplace','add_plain_inplace']:
        e.at('void EvaluatorCkksBase::'+method+'(','    njr::plain_used(plain.data());')
    e.after('multiply_plain(ciph, plain, accumulator);\n        return;\n    }','\n    njr::plain_used(plain.data());')
    e.save()
    e=core('ckks_encoder.h')
    e.at('void encode_internal(const T *values','        njr::encode_guard();')
    e.save()
    e=core('ckks_encoder.cpp')
    for t in ['double','int64_t']:e.at('void CKKSEncoder::encode_internal('+t,'    njr::encode_guard();')
    e.save()

    h=core('key/cpu_hoist.cpp')
    h.after('const auto &key_digits = keys.at_level(q).data(GaloisKeys::get_index(elt));',
            '\n  njr::Read rd(&key_digits,"hoisted",q,p);')
    h.before('const auto p_offset = key_digits[digit].data()[0].rns_num_q();','rd.digit(digit);\n    ')
    h.before('const auto* right=key+(limb<q','if(limb<q)++rd.qreads;else ++rd.preads;\n          ')
    h.before('dyadic_product_coeffmod(workspace.permuted_q.data()', '++rd.qreads;\n        ')
    h.before('dyadic_product_coeffmod(workspace.permuted_p.data()', '++rd.preads;\n        ')
    h.before('++workspace.last_counts.key_switch_count;', 'rd.finish();\n  ')
    h.save()
    h=core('key/keyswitch_hybrid.cpp')
    h.before('Ciphertext ciph_tmp, ciph_tmp2;', '''njr::Read rd(&kswitch_keys.at_level(base_q_size).data(key_index),"standard",base_q_size,base_p_size);
    ''')
    h.before('const auto &keys = kswitch_keys.at_level(base_q_size).data(key_index)[i];','rd.digit(i);\n        ')
    h.before('dyadic_product_coeffmod(t_poly_prod_iter[i][limb],','++rd.qreads;\n                ')
    h.before('dyadic_product_coeffmod(t_poly_prod_p_iter[i][j],','++rd.preads;\n                ',4)
    h.before('for (size_t i = 0; i < base_p_size; ++i)\n    {\n        inverse_ntt_negacyclic_harvey(tmp1','rd.finish();\n    ')
    h.before('multiply_poly_scalar_coeffmod(new_key[idx]',r'''if(njr::phase=="make_return")njr::simple("SK_tmp","return_source_Q_limb",1,0);
            ''')
    h.save()
    b=core('key/keyswitch_bv.cpp')
    b.before('multiply_poly_scalar_coeffmod(get<0>(I), coeff_count, factor,',r'''if(njr::phase=="make_return")njr::simple("SK_tmp","return_source_Q_limb",1,0);
            ''')
    b.after('size_t key_component_count = key_vector[0].data().size();',r'''
    njr::Read rd(njr::origin(&key_vector),"standard",decomp_modulus_size,1);
    // A separate counter for each actual limb keeps the OpenMP path race free.
    std::array<unsigned,64> bv_parts{};
    if (rns_modulus_size>bv_parts.size()) throw std::logic_error("BV audit dimension");''')
    b.before('// Multiply with keys and modular accumulate products',r'''if (I==0) rd.digit(J);
                ''')
    b.before('if (!lazy_reduction_counter)',r'''++bv_parts[I];
                        ''')
    b.before('// Perform modulus switching with scaling',r'''for(size_t i=0;i<decomp_modulus_size;++i)rd.qreads+=bv_parts[i];
    rd.preads=bv_parts[decomp_modulus_size];
    rd.finish();
    ''')
    b.save()
    b=core('basics/util/rlwe.cpp')
    b.before('poly_u.multiply(public_key[0]',r'''njr::simple("PK","encrypt",poly_u.rns_num_q(),poly_u.rns_num_p(),2);
    ''')
    b.before('destination[1].multiply(secret_key.poly()',r'''njr::simple(njr::phase=="make_low"?"SK_tmp":"SK","symmetric_zero",destination[1].rns_num_q(),destination[1].rns_num_p());
        ''')
    b.save()
    b=core('decryptor.cpp')
    b.before('compute_secret_key_array(encrypted_size - 1);\n\n    if (encrypted_size == 2)',r'''njr::simple("SK","decrypt",coeff_modulus_size,0);
    ''')
    b.before('set_poly(secret_key.data().data(),','njr::simple("SK","copy_decryptor",njr::nq,njr::np);\n    ')
    b.save()
    b=core('encryptor.cpp')
    b.before('set_public_key(public_key);','njr::simple("PK","copy_encryptor",njr::nq,njr::np,2);\n    ',2)
    b.save()
    b=core('keygenerator.cpp')
    b.before('secret_key_ = secret_key;','njr::simple("SK","copy_generator",njr::nq,njr::np);\n    ')
    b.before('set_poly(secret_key_.data().data(),','njr::simple("SK","copy_power_buffer",njr::nq,njr::np);\n    ')
    b.save()
    b=core('key/keyswitch_base.cpp')
    b.after('static_cast<KSwitchKeys &>(adapter) = switch_keys.at_level(limbs);',r'''
    njr::Adapter row_alias(switch_keys.at_level(limbs).data(0), adapter.data(0));''')
    b.before('set_poly(init_secret_key.data().data(),','njr::simple("SK","copy_relin_seed",njr::nq,njr::np);\n    ')
    b.before('set_poly_array(secret_key_array_.get(),','njr::simple("SK","copy_relin_expand",njr::nq,njr::np);\n    ')
    b.before('dyadic_product_coeffmod(get<0>(I), secret_key,','njr::simple("SK","square_secret_two_operands",njr::nq,njr::np,1,2);\n                         ')
    b.before('galois_tool->apply_galois_ntt(secret_key, coeff_modulus_size, galois_elt,','njr::simple("SK","permute_secret",njr::nq,njr::np);\n        ',2)
    b.save()
