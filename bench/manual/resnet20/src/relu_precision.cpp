// Isolated accuracy diagnostic. UNSAFE parameters; never a production entry.
// Uses a real OS-random, nonzero secret and the original application ReLU.
#include "poseidon/ckks_encoder.h"
#include "resnet20_retest_secret_audit.h"
#include "poseidon/decryptor.h"
#include "poseidon/encryptor.h"
#include "poseidon/keygenerator.h"
#include "poseidon/factory/poseidon_factory.h"
#include "poseidon/basics/randomtostd.h"
#include "poseidon/basics/util/ntt.h"
#include "poseidon/basics/util/common.h"
#include "poseidon/gpu/gpu_uploader.h"
#include "poseidon/gpu/gpu_parameter.h"
#include "poseidon/gpu/gpu_opt_flags.h"
#include "poseidon/gpu/gpu_stream_lanes.h"
#include "secure_sparse_secret.h"
#include <rmm/mr/device/cuda_memory_resource.hpp>
#include <rmm/mr/device/pool_memory_resource.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#ifdef POSEIDON_S2C_FIRST_ENABLE_TIMING
#include <nvtx3/nvToolsExt.h>
#endif

// Optional launch attribution only; disabled in clean timing runs.
class ReluPhaseRange {
    bool active=false;
public:
    ReluPhaseRange(const char *kind,int stage,int node=0) {
#ifdef POSEIDON_S2C_FIRST_ENABLE_TIMING
        static const bool enabled=[] {
            const char *raw=std::getenv("POSEIDON_RELU_PHASE_NVTX");
            return raw && std::string(raw)=="1";
        }();
        active=enabled;
        if(active)nvtxRangePushA((std::string("relu.phase/")+kind+"/"+
            std::to_string(stage)+"/"+std::to_string(node)).c_str());
#endif
    }
    ~ReluPhaseRange() {
#ifdef POSEIDON_S2C_FIRST_ENABLE_TIMING
        if(active)nvtxRangePop();
#endif
    }
};

using namespace poseidon;
using namespace poseidon::gpu;
using CT = GpuCiphertextData;
using Ref = std::vector<long double>;
using Complex = std::complex<long double>;
double original_application_relu(double x);

// Level layout of the hand-written ResNet20 chain. Every other diagnostic
// keeps the saved Q50 layout below; the ResNet20 application switches to the
// merged-mask Q49 layout by default, once at start-up and before any fixture
// or context is built (configure_resnet20_levels in
// bootstrap_network_precision.cpp).
//   entry_q              Q of the ReLU input, i.e. the Boot output (Q31).
//   conv_merged_masks    a convolution places its output channels with one
//                        mask level instead of a support mask and a selector,
//                        so it runs Q8 -> Q6 instead of Q9 -> Q6.
//   removed_q_prime      index of the saved Q50 prime left out of the chain,
//                        or -1. With merged masks the convolution's third
//                        prime (index 8) is unused; removing it gives Q49,
//                        and every level above Q8 keeps its physical prime.
int chain_total_q = 50;
int entry_q = 31;
int relu_q_consumed = 22;
bool conv_merged_masks = false;
int removed_q_prime = -1;

// The ReLU consumes relu_q_consumed Q (three stages and the tail): entry_q -> relu_output_q().
int relu_output_q() {return entry_q-relu_q_consumed;}
// The convolution ends at the Boot input Q6: one kernel level plus one
// (merged) or two (support mask + selector) placement levels.
int conv_input_q() {return 6+(conv_merged_masks?2:3);}

// Removes removed_q_prime from a saved Q prime list.
template<class T>
void apply_removed_q_prime(std::vector<T> &q) {
    if(removed_q_prime<0)return;
    if(static_cast<std::size_t>(removed_q_prime)>=q.size())
        throw std::logic_error("removed Q prime is outside the saved chain");
    q.erase(q.begin()+removed_q_prime);
}

bool use_relu_zero_copy_moddrop() {
    const char *raw=std::getenv("POSEIDON_RELU_ZERO_COPY_MODDROP");
    if(raw==nullptr || *raw=='\0')return true;
    const std::string value(raw);
    return value!="0" && value!="OFF" && value!="off" &&
        value!="false" && value!="FALSE";
}

bool use_relu_q_prefix_views() {
    const char *raw=std::getenv("POSEIDON_RELU_Q_PREFIX_VIEWS");
    if(raw==nullptr || *raw=='\0')return true;
    const std::string value(raw);
    return value!="0" && value!="OFF" && value!="off" &&
        value!="false" && value!="FALSE";
}

bool use_relu_leaf_fusion() {
    const char *raw=std::getenv("POSEIDON_RELU_LEAF_FUSION");
    if(raw==nullptr || *raw=='\0')return true;
    const std::string value(raw);
    return value!="0" && value!="OFF" && value!="off" &&
        value!="false" && value!="FALSE";
}

bool use_relu_basis_fusion() {
    const char *raw=std::getenv("POSEIDON_RELU_BASIS_FUSION");
    if(raw==nullptr || *raw=='\0')return true;
    const std::string value(raw);
    if(value!="0" && value!="1")throw std::invalid_argument("POSEIDON_RELU_BASIS_FUSION must be 0 or 1");
    return value=="1";
}

bool use_relu_relin_rescale() {
    const char *raw=std::getenv("POSEIDON_RELU_RELIN_RESCALE");
    if(!raw || std::string(raw)!="1")return false;
    // Two sequential roundings are a different reference contract. Respect
    // an explicit request to disable the existing two-prime rescale path.
    raw=std::getenv("POSEIDON_RESCALE_X2");
    if(!raw || !*raw)return true;
    const std::string value(raw);
    return value!="0" && value!="OFF" && value!="off" &&
        value!="false" && value!="FALSE";
}

// Diagnostic only: downloads are never called by observer-free online replay.
// Compare ciphertext residues, not just decoded values or predicted classes.
std::size_t require_exact_ciphertexts(const PoseidonContext &ctx,
    const CT &a,const CT &b,const std::string &label) {
    if(a.meta.parms_id!=b.meta.parms_id || a.meta.q_count!=b.meta.q_count ||
        a.meta.p_count!=b.meta.p_count || a.meta.degree!=b.meta.degree ||
        a.meta.scale!=b.meta.scale || a.meta.is_ntt_form!=b.meta.is_ntt_form ||
        a.size()!=b.size())
        throw std::runtime_error(label+" ciphertext metadata differs");
    Ciphertext host_a,host_b;
    GpuUploader::download_ciphertext(a,host_a,ctx);
    GpuUploader::download_ciphertext(b,host_b,ctx);
    const auto words=a.meta.degree*a.meta.q_count*a.size();
    if(!std::equal(host_a.data(),host_a.data()+words,host_b.data()))
        throw std::runtime_error(label+" ciphertext RNS residues differ");
    return words;
}

struct ReluModDropStats {
    std::size_t materialized_calls=0;
    std::size_t inplace_calls=0;
    std::size_t inplace_discarded_q_limbs=0;
    std::size_t prefix_multiply_calls=0;
    std::size_t prefix_multiply_plain_calls=0;
    std::size_t prefix_source_views=0;
    std::size_t prefix_discarded_q_limbs=0;
    std::size_t fused_leaf_calls=0;
    std::size_t fused_leaf_terms=0;
    std::size_t fused_leaf_adds_removed=0;
    std::size_t exact_leaf_checks=0;
    std::size_t exact_leaf_residues=0;
    std::size_t fused_basis_calls=0;
    std::size_t fused_basis_constants=0;
    std::size_t fused_basis_products=0;
    std::size_t exact_basis_checks=0;
    std::size_t exact_basis_residues=0;
};

struct Node {
    std::string type;
    int work, output, degree = 0, split = 0;
    double pre, scale;
    std::vector<double> coefficients;
    std::unique_ptr<Node> quotient, remainder;
};
struct Basis { int degree, work, output; double pre, scale; };
struct Stage {
    int degree, start, end;
    double input_scale, output_scale;
    std::vector<Basis> basis;
    std::unique_ptr<Node> tree;
};
std::unique_ptr<Node> read_node(std::istream &in) {
    auto n = std::make_unique<Node>();
    in >> n->type >> n->work >> n->output >> n->pre >> n->scale;
    if (n->type == "leaf") {
        in >> n->degree;
        if (n->degree < 1 || n->degree > 27 || n->degree%2 != 1)
            throw std::runtime_error("invalid leaf degree");
        n->coefficients.resize((n->degree+1)/2);
        for (auto &v : n->coefficients) in >> v;
    } else if (n->type == "combine") {
        in >> n->split;
        n->quotient = read_node(in); n->remainder = read_node(in);
    } else throw std::runtime_error("invalid node type");
    return n;
}

// Both contexts must receive the same sampled polynomial. Only their RNS
// encodings differ. Check each encoding before transforming it into NTT form.
struct EvaluationSecretCopy {
    const PoseidonContext &context;
    SecretKey &key;
};

SecretKey nonzero_secret(const PoseidonContext &ctx,
                         std::optional<EvaluationSecretCopy> evaluation_copy = std::nullopt) {
    const auto n = ctx.parameters_literal()->degree();
    const auto h = ctx.parameters_literal()->hamming_weight();
    if (!ctx.random_generator() || !ctx.random_generator()->use_random_seed())
        throw std::invalid_argument("manual ResNet-20 requires OS-seeded randomness");
    RandomToStandardAdapter engine(ctx.random_generator()->create());
    auto c = benchmark::resnet20_gpu::core::sample_balanced_sparse_secret(n, h, engine);
    struct Wipe { std::vector<std::int8_t> &v;
        ~Wipe() { util::poseidon_memzero(v.data(), v.size()); } } wipe{c};
    const auto encode = [&](const PoseidonContext &target, const char *role) {
        const auto id = target.crt_context()->key_parms_id();
        const auto &moduli = target.crt_context()->key_context_data()->coeff_modulus();
        if (target.parameters_literal()->degree() != n ||
            target.parameters_literal()->hamming_weight() != h)
            throw std::logic_error("incompatible RNS context for the main secret");
        SecretKey key;
        key.data().resize(target, id, n*moduli.size());
        for (std::size_t j=0; j<moduli.size(); ++j)
            for (std::size_t i=0; i<n; ++i)
                key.data().data()[j*n+i] = c[i] < 0 ? moduli[j].value()-1 : c[i];
        util::audit_resnet20_retest_secret(role, key.data().data(), n, moduli, h, true);
        util::ntt_negacyclic_harvey(util::RNSIter(key.data().data(), n), moduli.size(),
                                    target.crt_context()->small_ntt_tables());
        key.parms_id() = id;
        return key;
    };
    auto initial = encode(ctx, "main");
    if (evaluation_copy)
        evaluation_copy->key = encode(evaluation_copy->context, "main_evaluation_copy");
    std::cout << "SECRET h=" << h << " positive=" << h / 2 << " negative=" << h / 2
              << " source=OS_random nonzero=true" << '\n';
    return initial;
}

struct Pool {
    rmm::mr::cuda_memory_resource upstream;
    rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource> pool{&upstream, 1<<20, std::size_t(12)<<30};
    rmm::mr::device_memory_resource *previous = rmm::mr::get_current_device_resource();
    Pool() { rmm::mr::set_current_device_resource(&pool); }
    ~Pool() { rmm::mr::set_current_device_resource(previous); }
};

long double cheb(int degree, long double x) {
    long double a=1, b=x;
    if (degree == 0) return a;
    for (int d=2; d<=degree; ++d) { auto c=2*x*b-a; a=b; b=c; }
    return b;
}
long double plain_node(const Node &n, long double x) {
    if (n.type == "leaf") {
        long double y=0;
        for (std::size_t i=0; i<n.coefficients.size(); ++i)
            y += static_cast<long double>(n.coefficients[i])*cheb(2*i+1, x);
        return y;
    }
    return cheb(n.split, x)*plain_node(*n.quotient, x)+plain_node(*n.remainder, x);
}
Complex plain_complex_node(const Node &n, Complex x) {
    auto basis = [&](int degree) {
        Complex a=1, b=x;
        for (int d=2; d<=degree; ++d) { auto c=2.0L*x*b-a; a=b; b=c; }
        return b;
    };
    if (n.type == "leaf") {
        Complex y=0;
        for (std::size_t i=0; i<n.coefficients.size(); ++i)
            y += static_cast<long double>(n.coefficients[i])*basis(2*i+1);
        return y;
    }
    return basis(n.split)*plain_complex_node(*n.quotient,x)+plain_complex_node(*n.remainder,x);
}

class Replay {
    const PoseidonContext &ctx;
    CKKSEncoder &encoder;
    Decryptor &decryptor;
    GpuParameterData &parameters;
    GpuRelinKeysData &keys;
    GpuEvaluator eval;
    int stage = 0;
    std::map<int, CT> basis;
    const CT *borrowed_basis1 = nullptr;
    Ref stage_input;
    bool observe;
    const CT &basis_at(int deg) const {
        return (deg==1 && borrowed_basis1!=nullptr)?*borrowed_basis1:basis.at(deg);
    }
    bool has_basis(int deg) const {
        return (deg==1 && borrowed_basis1!=nullptr) || basis.count(deg)!=0;
    }
    enum class PlainMode { uncached, capture, replay };
    struct CachedPlain {
        std::size_t q_count;
        double value,scale;
        std::unique_ptr<GpuPlaintextData> data;
    };
    PlainMode plain_mode=PlainMode::uncached;
    std::vector<CachedPlain> plain_cache;
    std::size_t plain_index=0;
    std::unique_ptr<GpuPlaintextData> transient_plain;
    std::function<void(const CT &,CT &)> relinearize_callback;
    std::function<void(const CT &,CT &)> relinearize_rescale_callback;
    std::function<void(const CT &,CT &,bool)> relinearize_rescale_x1_callback;
    std::function<bool(const CT &,const CT &,std::uint32_t,CT &,CT &)> relinearize_rescale_pair_callback;
    const bool zero_copy_moddrop=use_relu_zero_copy_moddrop();
    const bool q_prefix_views=use_relu_q_prefix_views();
    const bool leaf_fusion;
    const bool basis_fusion;
    bool basis_preparation_checks=false;
    ReluModDropStats moddrop_stats;
public:
    double max_scale_drift = 0;
    // Diagnostic boundary only; callers retain their own ciphertext outputs.
    void release_scratch() { borrowed_basis1 = nullptr; basis.clear(); stage_input.clear(); }
    // POSEIDON_OPT_RELU_STREAMS=N: independent Chebyshev basis products and
    // the two halves of the root BSGS split run on N CUDA streams. Only in
    // plaintext replay (the host issue order, and so the cached plaintext
    // order, is unchanged) and never with observer or exactness checks.
    // The joint/paired relin-rescale paths (POSEIDON_RELU_RELIN_RESCALE=1)
    // use GpuKeySwitchHandler scratch that is shared by all streams, so the
    // ReLU then stays on one stream.
    std::size_t relu_lanes() const {
        if(observe || basis_preparation_checks || plain_mode!=PlainMode::replay)return 1;
        if(use_relu_relin_rescale())return 1;
        const int value=opt_flag_value(OptFlag::ReluStreams);
        return value>1?std::min<std::size_t>(static_cast<std::size_t>(value),4):1;
    }
    Replay(const PoseidonContext &c, CKKSEncoder &e, Decryptor &d, GpuParameterData &p, GpuRelinKeysData &k,
        bool enable_observer=true,bool enable_leaf_fusion=use_relu_leaf_fusion(),
        bool enable_basis_fusion=use_relu_basis_fusion())
        : ctx(c), encoder(e), decryptor(d), parameters(p), keys(k), eval(p), observe(enable_observer),
          leaf_fusion(enable_leaf_fusion && q_prefix_views),
          basis_fusion(enable_basis_fusion && q_prefix_views) {}
    void begin_plaintext_capture() {
        if(plain_mode!=PlainMode::uncached)throw std::logic_error("plaintext cache mode already active");
        plain_cache.clear();plain_index=0;transient_plain.reset();plain_mode=PlainMode::capture;
    }
    void finish_plaintext_capture() {
        if(plain_mode!=PlainMode::capture)throw std::logic_error("plaintext capture is not active");
        plain_mode=PlainMode::uncached;
    }
    void begin_plaintext_replay() {
        if(plain_mode!=PlainMode::uncached || plain_cache.empty())
            throw std::logic_error("plaintext cache is unavailable for replay");
        plain_index=0;transient_plain.reset();plain_mode=PlainMode::replay;
    }
    void finish_plaintext_replay() {
        if(plain_mode!=PlainMode::replay || plain_index!=plain_cache.size())
            throw std::logic_error("plaintext replay did not consume the captured plan");
        plain_mode=PlainMode::uncached;
    }
    std::size_t plaintext_cache_size() const {return plain_cache.size();}
    void set_relinearize_callback(std::function<void(const CT &,CT &)> callback,
        std::function<void(const CT &,CT &)> rescale_callback={},
        std::function<void(const CT &,CT &,bool)> rescale_x1_callback={},
        std::function<bool(const CT &,const CT &,std::uint32_t,CT &,CT &)> rescale_pair_callback={}) {
        relinearize_callback=std::move(callback);
        relinearize_rescale_callback=std::move(rescale_callback);
        relinearize_rescale_x1_callback=std::move(rescale_x1_callback);
        relinearize_rescale_pair_callback=std::move(rescale_pair_callback);
    }
    void clear_relinearize_callback() {
        relinearize_callback={};
        relinearize_rescale_callback={};
        relinearize_rescale_x1_callback={};
        relinearize_rescale_pair_callback={};
    }
    void reset_moddrop_stats() {moddrop_stats={};}
    const ReluModDropStats &get_moddrop_stats() const {return moddrop_stats;}
    bool zero_copy_moddrop_enabled() const {return zero_copy_moddrop;}
    bool q_prefix_views_enabled() const {return q_prefix_views;}
    bool leaf_fusion_enabled() const {return leaf_fusion;}
    bool basis_fusion_enabled() const {return basis_fusion;}
    void set_basis_preparation_checks(bool enabled) {basis_preparation_checks=enabled;}
    CT drop(const CT &x, int consumed) {
        if (consumed<0 || consumed>=entry_q || x.meta.q_count < entry_q-consumed)
            throw std::runtime_error("invalid Q alignment");
        ++moddrop_stats.materialized_calls;
        CT y; eval.drop_modulus(x, y, parameters.get_level_by_q_count(entry_q-consumed).parms_id); return y;
    }
    CT drop_owned(CT x, int consumed) {
        if (consumed<0 || consumed>=entry_q || x.meta.q_count < entry_q-consumed)
            throw std::runtime_error("invalid owned Q alignment");
        if(!zero_copy_moddrop)return drop(x,consumed);
        const auto target_q=static_cast<std::size_t>(entry_q-consumed);
        moddrop_stats.inplace_discarded_q_limbs+=x.meta.q_count-target_q;
        eval.drop_modulus_inplace(
            x,parameters.get_level_by_q_count(target_q).parms_id);
        ++moddrop_stats.inplace_calls;
        return x;
    }
    void scale_check(const CT &x, double expected) {
        double delta=std::abs(std::log2(x.meta.scale)-expected);
        if (!std::isfinite(delta) || delta>1e-8) throw std::runtime_error("scale witness mismatch");
        max_scale_drift=std::max(max_scale_drift, delta);
    }
    const GpuPlaintextData &scalar_at(double value,std::size_t q_count,
        parms_id_type parms_id,double scale) {
        if(plain_mode==PlainMode::replay) {
            if(plain_index>=plain_cache.size())throw std::logic_error("plaintext replay exceeded captured plan");
            auto &cached=plain_cache[plain_index++];
            if(cached.q_count!=q_count || cached.value!=value || cached.scale!=scale)
                throw std::logic_error("plaintext replay differs from captured plan");
            return *cached.data;
        }
        Plaintext p; encoder.encode(value,parms_id,scale,p);
        auto uploaded=std::make_unique<GpuPlaintextData>(GpuUploader::upload_plaintext(p, 0));
        if(plain_mode==PlainMode::capture) {
            plain_cache.push_back({q_count,value,scale,std::move(uploaded)});
            return *plain_cache.back().data;
        }
        transient_plain=std::move(uploaded);return *transient_plain;
    }
    const GpuPlaintextData &scalar(double value,const CT &x,double scale) {
        return scalar_at(value,x.meta.q_count,x.meta.parms_id,scale);
    }
    CT mul(const CT &a, const CT &b) {
        CT raw,out;eval.multiply(a,b,raw);
        if(relinearize_callback)relinearize_callback(raw,out);
        else eval.relinearize(raw,keys,out);
        return out;
    }
    CT mul_q_prefix(const CT &a,const CT &b,int consumed,
        bool view_a,bool view_b,bool relinearize_now=true) {
        if(consumed<0 || consumed>=entry_q)
            throw std::runtime_error("invalid multiply Q-prefix alignment");
        const auto target_q=static_cast<std::size_t>(entry_q-consumed);
        if(a.meta.q_count<target_q || b.meta.q_count<target_q ||
            (!view_a && a.meta.q_count!=target_q) ||
            (!view_b && b.meta.q_count!=target_q))
            throw std::runtime_error("multiply Q-prefix source level mismatch");
        if(!q_prefix_views) {
            CT a_dropped,b_dropped;
            const CT *left=&a,*right=&b;
            if(view_a) {a_dropped=drop(a,consumed);left=&a_dropped;}
            if(view_b) {b_dropped=drop(b,consumed);right=&b_dropped;}
            if(relinearize_now)return mul(*left,*right);
            CT raw;eval.multiply(*left,*right,raw);return raw;
        }
        ++moddrop_stats.prefix_multiply_calls;
        moddrop_stats.prefix_source_views+=std::size_t(view_a)+std::size_t(view_b);
        if(view_a)moddrop_stats.prefix_discarded_q_limbs+=a.meta.q_count-target_q;
        if(view_b)moddrop_stats.prefix_discarded_q_limbs+=b.meta.q_count-target_q;
        CT raw,out;
        eval.multiply_q_prefix(a,b,raw,
            parameters.get_level_by_q_count(target_q).parms_id);
        if(!relinearize_now)return raw;
        if(relinearize_callback)relinearize_callback(raw,out);
        else eval.relinearize(raw,keys,out);
        return out;
    }
    CT mul_add_q_prefix(const CT &a,const CT &b,const CT &addend,int consumed,
        bool view_a,bool view_b) {
        if(consumed<0 || consumed>=entry_q)
            throw std::runtime_error("invalid multiply-add Q-prefix alignment");
        const auto target_q=static_cast<std::size_t>(entry_q-consumed);
        if(a.meta.q_count<target_q || b.meta.q_count<target_q ||
            addend.meta.q_count<target_q ||
            (!view_a && a.meta.q_count!=target_q) ||
            (!view_b && b.meta.q_count!=target_q))
            throw std::runtime_error("multiply-add Q-prefix source level mismatch");
        scale_check(addend,std::log2(a.meta.scale*b.meta.scale));
        ++moddrop_stats.prefix_multiply_calls;
        moddrop_stats.prefix_source_views+=std::size_t(view_a)+std::size_t(view_b);
        if(view_a)moddrop_stats.prefix_discarded_q_limbs+=a.meta.q_count-target_q;
        if(view_b)moddrop_stats.prefix_discarded_q_limbs+=b.meta.q_count-target_q;
        CT out;
        eval.multiply_add_q_prefix(a,b,addend,out,
            parameters.get_level_by_q_count(target_q).parms_id);
        return out;
    }
    CT multiply_plain_q_prefix(const CT &source,int consumed,
        double value,double plain_scale) {
        if(consumed<0 || consumed>=entry_q)
            throw std::runtime_error("invalid multiply-plain Q-prefix alignment");
        const auto target_q=static_cast<std::size_t>(entry_q-consumed);
        if(source.meta.q_count<target_q)
            throw std::runtime_error("multiply-plain Q-prefix source level mismatch");
        const auto target_id=parameters.get_level_by_q_count(target_q).parms_id;
        const auto &plain=scalar_at(value,target_q,target_id,plain_scale);
        CT product;
        if(!q_prefix_views) {
            auto materialized=drop(source,consumed);
            eval.multiply_plain(materialized,plain,product);
            return product;
        }
        ++moddrop_stats.prefix_multiply_plain_calls;
        ++moddrop_stats.prefix_source_views;
        moddrop_stats.prefix_discarded_q_limbs+=source.meta.q_count-target_q;
        eval.multiply_plain_q_prefix(source,plain,product);
        return product;
    }
    CT rescale(CT x, int output, double expected) {
        int count = static_cast<int>(x.meta.q_count)-(entry_q-output);
        if (count<0) throw std::runtime_error("negative rescale count");
        if (count) { CT y; eval.rescale_many(x, y, count); x=std::move(y); }
        scale_check(x, expected); return x;
    }
    // Only floating-roundoff metadata reconciliation before add/sub; cannot
    // change a physical scale by a meaningful amount to make a test pass.
    void reconcile(const CT &a, CT &b) {
        scale_check(b, std::log2(a.meta.scale)); b.meta.scale=a.meta.scale;
    }
    std::vector<std::complex<double>> decoded(const CT &x) {
        if(!observe)throw std::logic_error("observer disabled for performance replay");
        Ciphertext c; GpuUploader::download_ciphertext(x, c, ctx);
        Plaintext p; decryptor.decrypt(c, p);
        std::vector<std::complex<double>> got; encoder.decode(p, got);
        return got;
    }
    // Explicitly outside the online interval: the resident performance path
    // calls this only after CUPTI collection and wall/event timing have ended.
    // Keeping it separate from decoded() preserves the fail-closed rule that
    // no observer can be used while performance replay is active.
    std::vector<std::complex<double>> decoded_after_timing(const CT &x) {
        Ciphertext c;GpuUploader::download_ciphertext(x,c,ctx);
        Plaintext p;decryptor.decrypt(c,p);
        std::vector<std::complex<double>> got;encoder.decode(p,got);return got;
    }
    template<class T>
    double check(const std::string &name, const CT &x, const std::vector<T> &expected) {
        if(!observe){(void)name;(void)x;(void)expected;return 0;}
        const auto got=decoded(x);
        if (got.size()!=expected.size()) throw std::runtime_error("slot count mismatch");
        long double squares=0; double worst=0, imag=0, magnitude=0;
        for (std::size_t i=0; i<got.size(); ++i) {
            double error=std::abs(Complex(got[i])-expected[i]);
            if (!std::isfinite(error)) throw std::runtime_error("nonfinite decryption error");
            worst=std::max(worst,error); squares+=error*error;
            imag=std::max(imag,std::abs(got[i].imag())); magnitude=std::max(magnitude,double(std::abs(expected[i])));
        }
        std::cout << "CHECK " << name << " q=" << x.meta.q_count << " log_scale=" << std::log2(x.meta.scale)
            << " max_abs=" << worst << " rms=" << std::sqrt(squares/got.size()) << " max_imag=" << imag
            << " reference_max_abs=" << magnitude << std::endl;
        return worst;
    }
    CT fused_leaf(const Node &n) {
        if(n.coefficients.empty() || n.coefficients.size()>4 ||
            n.work<0 || n.work>=entry_q)
            throw std::runtime_error("unsupported fused ReLU leaf schedule");
        const auto q=static_cast<std::size_t>(entry_q-n.work);
        const auto id=parameters.get_level_by_q_count(q).parms_id;
        std::vector<const CT *> terms;
        std::vector<const GpuPlaintextData *> plains;
        std::vector<std::unique_ptr<GpuPlaintextData>> uncached_plains;
        for(std::size_t i=0;i<n.coefficients.size();++i) {
            const auto &term=basis_at(2*i+1);
            if(term.meta.q_count<q)throw std::runtime_error("fused leaf Q-prefix underflow");
            // Same coefficients, term order, Q level and encoding scales as
            // the unfused loop. Do not prune even a zero coefficient.
            terms.push_back(&term);
            plains.push_back(&scalar_at(n.coefficients[i],q,id,
                std::exp2(n.pre)/term.meta.scale));
            if(plain_mode==PlainMode::uncached)
                uncached_plains.push_back(std::move(transient_plain));
            ++moddrop_stats.prefix_source_views;
            moddrop_stats.prefix_discarded_q_limbs+=term.meta.q_count-q;
        }
        CT out;eval.multiply_plain_sum_q_prefix(terms,plains,out);
        ++moddrop_stats.fused_leaf_calls;
        moddrop_stats.fused_leaf_terms+=terms.size();
        moddrop_stats.fused_leaf_adds_removed+=terms.size()-1;
        if(observe) {
            CT reference;
            for(std::size_t i=0;i<terms.size();++i) {
                CT product;eval.multiply_plain_q_prefix(*terms[i],*plains[i],product);
                if(i==0)reference=std::move(product);
                else {reconcile(reference,product);CT sum;
                    eval.add(reference,product,sum);reference=std::move(sum);}
            }
            moddrop_stats.exact_leaf_residues+=require_exact_ciphertexts(
                ctx,out,reference,"ReLU fused leaf");
            ++moddrop_stats.exact_leaf_checks;
        }
        return out;
    }
    CT node(const Node &n, int heap=1, bool defer_relin=false) {
        const ReluPhaseRange phase("node",stage,heap);
        const bool joint_x2=n.type!="leaf" && n.output-n.work==2 &&
            (!relinearize_callback || relinearize_rescale_callback) &&
            use_relu_relin_rescale();
        const bool joint_x1=n.type!="leaf" && n.output-n.work==1 &&
            (!relinearize_callback || relinearize_rescale_x1_callback) &&
            use_relu_relin_rescale() &&
            poseidon::gpu::opt_flag(poseidon::gpu::OptFlag::RelinRescaleX1);
        const bool joint=joint_x2 || joint_x1;
        const bool fuse_combine=n.type!="leaf" && q_prefix_views && !observe;
        CT out;
        if (n.type == "leaf" && leaf_fusion) {
            out=fused_leaf(n);
        } else if (n.type == "leaf") {
            for (std::size_t i=0; i<n.coefficients.size(); ++i) {
                const auto &term=basis_at(2*i+1);
                auto product=multiply_plain_q_prefix(term,n.work,
                    n.coefficients[i],std::exp2(n.pre)/term.meta.scale);
                if (i==0) out=std::move(product);
                else { reconcile(out, product); CT sum; eval.add(out,product,sum); out=std::move(sum); }
            }
        } else if (fuse_combine) {
            const bool lazy_rem=n.remainder->type=="combine" &&
                n.remainder->output==n.remainder->work &&
                n.remainder->output==n.work;
            auto quotient=node(*n.quotient,2*heap+1,false);
            auto remainder=node(*n.remainder,2*heap,lazy_rem);
            quotient=drop_owned(std::move(quotient),n.work);
            remainder=drop_owned(std::move(remainder),n.work);
            out=mul_add_q_prefix(basis_at(n.split),quotient,remainder,n.work,true,false);
        } else {
            CT quotient,remainder;
            {
                // Same evaluation order as before (quotient, then remainder);
                // at the root the quotient subtree runs on a second stream.
                std::optional<GpuStreamLanes> split;
                if(heap==1 && relu_lanes()>1)split.emplace(2);
                {
                    std::optional<GpuLaneScope> lane;
                    if(split)lane.emplace(*split,1);
                    quotient=node(*n.quotient,2*heap+1);
                }
                remainder=node(*n.remainder,2*heap);
                if(split)split->join();
            }
            quotient=drop_owned(std::move(quotient),n.work);
            remainder=drop_owned(std::move(remainder),n.work);
            auto product=mul_q_prefix(
                basis_at(n.split),quotient,n.work,true,false,!joint);
            reconcile(product,remainder);
            eval.add(product,remainder,out);
        }
        scale_check(out,n.pre);
        if(defer_relin) {
            return out;
        }
        if(joint_x2) {
            // Adding the size-2 remainder only changes c0/c1. The c2 and
            // its KeySwitch rounding stay identical to the original node.
            CT result;
            if(relinearize_rescale_callback)relinearize_rescale_callback(out,result);
            else eval.relinearize_rescale_x2_hybrid(out,keys,result);
            if(observe) {
                CT relin,reference;
                if(relinearize_callback)relinearize_callback(out,relin);
                else eval.relinearize(out,keys,relin);
                eval.rescale_many(relin,reference,2);
                require_exact_ciphertexts(ctx,result,reference,"ReLU joint relin-rescale");
            }
            out=std::move(result);scale_check(out,n.scale);
        } else if(joint_x1) {
            CT result;
            if(relinearize_rescale_x1_callback)relinearize_rescale_x1_callback(out,result,false);
            else eval.relinearize_rescale_x1_hybrid(out,keys,result,false);
            if(observe) {
                CT relin,reference;
                if(relinearize_callback)relinearize_callback(out,relin);
                else eval.relinearize(out,keys,relin);
                eval.rescale_many(relin,reference,1);
                require_exact_ciphertexts(ctx,result,reference,"ReLU joint relin-rescale_x1");
            }
            out=std::move(result);scale_check(out,n.scale);
        } else {
            if(out.size()==3) {
                CT relin_out;
                if(relinearize_callback)relinearize_callback(out,relin_out);
                else eval.relinearize(out,keys,relin_out);
                out=std::move(relin_out);
            }
            out=rescale(std::move(out),n.output,n.scale);
        }
        if(observe) {
            Ref ref(stage_input.size());
            for (std::size_t i=0; i<ref.size(); ++i) ref[i]=plain_node(n,stage_input[i]);
            check("stage"+std::to_string(stage)+"/node"+std::to_string(heap),out,ref);
        }
        return out;
    }
    CT fused_basis_correction(const CT &product,int diff,int work) {
        const CT *correction=diff?&basis_at(diff):nullptr;
        const double plain_scale=correction?product.meta.scale/correction->meta.scale:product.meta.scale;
        // Encode precisely the original positive constant/alignment plaintext.
        // Doubling and subtraction happen in RNS, not through new coefficients.
        const auto &plain=scalar(1,product,plain_scale);
        if(correction) {
            ++moddrop_stats.prefix_source_views;
            moddrop_stats.prefix_discarded_q_limbs+=correction->meta.q_count-product.meta.q_count;
            ++moddrop_stats.fused_basis_products;
        } else ++moddrop_stats.fused_basis_constants;
        CT out;eval.double_sub_plain_q_prefix(product,plain,out,correction);
        ++moddrop_stats.fused_basis_calls;
        if(observe || basis_preparation_checks) {
            CT twice,reference;eval.add(product,product,twice);
            if(correction) {
                CT aligned;eval.multiply_plain_q_prefix(*correction,plain,aligned);
                reconcile(twice,aligned);eval.sub(twice,aligned,reference);
            } else eval.sub_plain(twice,plain,reference);
            moddrop_stats.exact_basis_residues+=require_exact_ciphertexts(
                ctx,out,reference,"ReLU basis correction");
            ++moddrop_stats.exact_basis_checks;
        }
        if(product.meta.q_count!=static_cast<std::size_t>(entry_q-work))
            throw std::runtime_error("basis correction Q witness mismatch");
        return out;
    }
    CT component_body(const Stage &s, Ref &ref, int index, double &max_error) {
        stage=index;if(observe)stage_input=ref;
        {
        const ReluPhaseRange basis_phase("basis",index);
        const char *pair_env=std::getenv("POSEIDON_GPU_RELIN_PAIR");
        const bool pair_enabled=pair_env && std::string(pair_env)=="1" &&
            poseidon::gpu::opt_flag(poseidon::gpu::OptFlag::RelinRescalePair);
        const auto split_cheb=[](int degree,int &l,int &r,int &d) {
            l=1; while (2*l<degree) l*=2; r=degree-l; d=l-r;
        };
        // Basis products whose operands come from earlier waves are
        // independent: each wave forks over the lanes and joins before a
        // product that needs one of its outputs (relu_lanes() is 1 whenever
        // the paired/joint relin-rescale paths below are enabled).
        const std::size_t lanes=relu_lanes();
        std::optional<GpuStreamLanes> wave;
        std::set<int> wave_outputs;std::size_t wave_size=0;
        for (std::size_t idx=0; idx<s.basis.size(); ++idx) {
            const auto &b=s.basis[idx];
            int left=1,right=0,diff=0;
            split_cheb(b.degree,left,right,diff);
            if(lanes>1) {
                const bool depends=wave_outputs.count(left) || wave_outputs.count(right) ||
                    (diff && wave_outputs.count(diff));
                if(!wave || depends) {
                    wave.reset();wave.emplace(lanes);wave_outputs.clear();wave_size=0;
                }
            }
            std::optional<GpuLaneScope> lane;
            if(wave)lane.emplace(*wave,wave_size++);
            const int drop_cnt=b.output-b.work;
            bool can_pair_next=false;
            int left1=1,right1=0,diff1=0;
            if(pair_enabled && basis_fusion && use_relu_relin_rescale() &&
               idx+1<s.basis.size() &&
               (!relinearize_callback || relinearize_rescale_pair_callback) &&
               (drop_cnt==1 ? poseidon::gpu::opt_flag(poseidon::gpu::OptFlag::RelinRescaleX1)
                            : drop_cnt==2)) {
                const auto &b1=s.basis[idx+1];
                split_cheb(b1.degree,left1,right1,diff1);
                can_pair_next=(b1.work==b.work && b1.output==b.output &&
                    has_basis(left1) && has_basis(right1) &&
                    (diff1==0 || has_basis(diff1)));
            }
            if(can_pair_next) {
                const auto &b1=s.basis[idx+1];
                const auto drop_u32=static_cast<std::uint32_t>(drop_cnt);
                auto prepare_one=[&](const Basis &bi,int li,int ri,int di,CT &ref_rescaled) {
                    if(bi.work<0 || bi.work>=entry_q)
                        throw std::runtime_error("invalid basis Q-prefix alignment");
                    const auto target_q=static_cast<std::size_t>(entry_q-bi.work);
                    const auto target_id=parameters.get_level_by_q_count(target_q).parms_id;
                    const auto &lhs=basis_at(li);
                    const auto &rhs=basis_at(ri);
                    if(lhs.meta.q_count<target_q || rhs.meta.q_count<target_q)
                        throw std::runtime_error("basis multiply Q-prefix source level mismatch");
                    ++moddrop_stats.prefix_multiply_calls;
                    moddrop_stats.prefix_source_views+=2;
                    moddrop_stats.prefix_discarded_q_limbs+=
                        (lhs.meta.q_count-target_q)+(rhs.meta.q_count-target_q);
                    const CT *corr=di?&basis_at(di):nullptr;
                    const double prod_scale=lhs.meta.scale*rhs.meta.scale;
                    const double pscale=corr?prod_scale/corr->meta.scale:prod_scale;
                    const auto &plain=scalar_at(1,target_q,target_id,pscale);
                    if(corr) {
                        ++moddrop_stats.prefix_source_views;
                        moddrop_stats.prefix_discarded_q_limbs+=corr->meta.q_count-target_q;
                        ++moddrop_stats.fused_basis_products;
                    } else ++moddrop_stats.fused_basis_constants;
                    if(observe || basis_preparation_checks) {
                        CT unfused_raw,relin_chk,twice,ref_corr;
                        eval.multiply_q_prefix(lhs,rhs,unfused_raw,target_id);
                        if(relinearize_callback)relinearize_callback(unfused_raw,relin_chk);
                        else eval.relinearize(unfused_raw,keys,relin_chk);
                        eval.add(relin_chk,relin_chk,twice);
                        if(corr) {
                            CT aligned;eval.multiply_plain_q_prefix(*corr,plain,aligned);
                            reconcile(twice,aligned);eval.sub(twice,aligned,ref_corr);
                        } else eval.sub_plain(twice,plain,ref_corr);
                        eval.rescale_many(ref_corr,ref_rescaled,drop_u32);
                    }
                    CT raw;
                    eval.multiply_double_sub_plain_q_prefix(lhs,rhs,plain,raw,corr);
                    ++moddrop_stats.fused_basis_calls;
                    scale_check(raw,bi.pre);
                    return raw;
                };
                CT ref_rescaled0,ref_rescaled1;
                auto raw0=prepare_one(b,left,right,diff,ref_rescaled0);
                auto raw1=prepare_one(b1,left1,right1,diff1,ref_rescaled1);
                CT result0,result1;
                const bool ok=relinearize_rescale_pair_callback
                    ? relinearize_rescale_pair_callback(raw0,raw1,drop_u32,result0,result1)
                    : eval.try_relinearize_rescale_pair(
                          raw0,raw1,keys,drop_u32,
                          poseidon::gpu::PairRelinPostOp::DoubleModDownOnly,
                          nullptr,nullptr,nullptr,result0,result1);
                if(!ok) {
                    if(drop_cnt==1) {
                        if(relinearize_rescale_x1_callback) {
                            relinearize_rescale_x1_callback(raw0,result0,true);
                            relinearize_rescale_x1_callback(raw1,result1,true);
                        } else {
                            eval.relinearize_rescale_x1_hybrid(raw0,keys,result0,true);
                            eval.relinearize_rescale_x1_hybrid(raw1,keys,result1,true);
                        }
                    } else {
                        throw std::runtime_error("ReLU paired basis relin-rescale x2 unexpectedly rejected");
                    }
                }
                scale_check(result0,b.scale);
                scale_check(result1,b1.scale);
                if(observe || basis_preparation_checks) {
                    require_exact_ciphertexts(ctx,result0,ref_rescaled0,"ReLU paired basis relin-rescale 0");
                    moddrop_stats.exact_basis_residues+=std::size_t(2)*65536*static_cast<std::size_t>(entry_q-b.work);
                    ++moddrop_stats.exact_basis_checks;
                    require_exact_ciphertexts(ctx,result1,ref_rescaled1,"ReLU paired basis relin-rescale 1");
                    moddrop_stats.exact_basis_residues+=std::size_t(2)*65536*static_cast<std::size_t>(entry_q-b1.work);
                    ++moddrop_stats.exact_basis_checks;
                }
                if(observe) {
                    Ref expected0(ref.size()),expected1(ref.size());
                    for (std::size_t i=0; i<ref.size(); ++i) {
                        expected0[i]=cheb(b.degree,ref[i]);
                        expected1[i]=cheb(b1.degree,ref[i]);
                    }
                    check("stage"+std::to_string(stage)+"/T"+std::to_string(b.degree),result0,expected0);
                    check("stage"+std::to_string(stage)+"/T"+std::to_string(b1.degree),result1,expected1);
                }
                basis.emplace(b.degree,std::move(result0));
                basis.emplace(b1.degree,std::move(result1));
                wave_outputs.insert(b.degree);wave_outputs.insert(b1.degree);
                ++idx;
                continue;
            }
            const bool joint_basis_x1=basis_fusion && b.output-b.work==1 &&
                (!relinearize_callback || relinearize_rescale_x1_callback) &&
                use_relu_relin_rescale() &&
                poseidon::gpu::opt_flag(poseidon::gpu::OptFlag::RelinRescaleX1);
            CT result;
            if(joint_basis_x1) {
                if(b.work<0 || b.work>=entry_q)
                    throw std::runtime_error("invalid joint x1 basis Q-prefix alignment");
                const auto target_q=static_cast<std::size_t>(entry_q-b.work);
                const auto target_id=parameters.get_level_by_q_count(target_q).parms_id;
                const auto &lhs=basis_at(left);
                const auto &rhs=basis_at(right);
                if(lhs.meta.q_count<target_q || rhs.meta.q_count<target_q)
                    throw std::runtime_error("joint x1 basis multiply Q-prefix source level mismatch");
                ++moddrop_stats.prefix_multiply_calls;
                moddrop_stats.prefix_source_views+=2;
                moddrop_stats.prefix_discarded_q_limbs+=
                    (lhs.meta.q_count-target_q)+(rhs.meta.q_count-target_q);
                const CT *correction=diff?&basis_at(diff):nullptr;
                const double prod_scale=lhs.meta.scale*rhs.meta.scale;
                const double plain_scale=correction?prod_scale/correction->meta.scale:prod_scale;
                const auto &plain=scalar_at(1,target_q,target_id,plain_scale);
                if(correction) {
                    ++moddrop_stats.prefix_source_views;
                    moddrop_stats.prefix_discarded_q_limbs+=correction->meta.q_count-target_q;
                    ++moddrop_stats.fused_basis_products;
                } else ++moddrop_stats.fused_basis_constants;
                CT relin_for_check;
                if(observe || basis_preparation_checks) {
                    CT unfused_raw;
                    eval.multiply_q_prefix(lhs,rhs,unfused_raw,target_id);
                    if(relinearize_callback)relinearize_callback(unfused_raw,relin_for_check);
                    else eval.relinearize(unfused_raw,keys,relin_for_check);
                }
                CT raw;
                eval.multiply_double_sub_plain_q_prefix(lhs,rhs,plain,raw,correction);
                ++moddrop_stats.fused_basis_calls;
                scale_check(raw,b.pre);
                if(relinearize_rescale_x1_callback)relinearize_rescale_x1_callback(raw,result,true);
                else eval.relinearize_rescale_x1_hybrid(raw,keys,result,true);
                scale_check(result,b.scale);
                if(observe || basis_preparation_checks) {
                    CT twice,ref_corr,ref_rescaled;
                    eval.add(relin_for_check,relin_for_check,twice);
                    if(correction) {
                        CT aligned;eval.multiply_plain_q_prefix(*correction,plain,aligned);
                        reconcile(twice,aligned);eval.sub(twice,aligned,ref_corr);
                    } else eval.sub_plain(twice,plain,ref_corr);
                    eval.rescale_many(ref_corr,ref_rescaled,1);
                    require_exact_ciphertexts(ctx,result,ref_rescaled,"ReLU joint basis relin-rescale_x1");
                    moddrop_stats.exact_basis_residues+=std::size_t(2)*65536*static_cast<std::size_t>(entry_q-b.work);
                    ++moddrop_stats.exact_basis_checks;
                }
            } else {
                auto product=mul_q_prefix(
                    basis_at(left),basis_at(right),b.work,true,true);
                CT corrected;
                if(basis_fusion) {
                    corrected=fused_basis_correction(product,diff,b.work);
                } else {
                    CT twice; eval.add(product,product,twice);
                    if (diff==0) {
                        const auto &p=scalar(1,twice,twice.meta.scale); eval.sub_plain(twice,p,corrected);
                    } else {
                        const auto &d=basis_at(diff);
                        auto aligned=multiply_plain_q_prefix(
                            d,b.work,1,twice.meta.scale/d.meta.scale);
                        reconcile(twice,aligned);
                        eval.sub(twice,aligned,corrected);
                    }
                }
                scale_check(corrected,b.pre);
                result=rescale(std::move(corrected),b.output,b.scale);
            }
            if(observe) {
                Ref expected(ref.size());
                for (std::size_t i=0; i<ref.size(); ++i) expected[i]=cheb(b.degree,ref[i]);
                check("stage"+std::to_string(stage)+"/T"+std::to_string(b.degree),result,expected);
            }
            basis.emplace(b.degree,std::move(result));
            wave_outputs.insert(b.degree);
        }
        wave.reset();
        }
        auto out=node(*s.tree);
        if(observe) {
            for (auto &v:ref) v=plain_node(*s.tree,v);
            max_error=check("P"+std::to_string(s.degree)+"_stage"+std::to_string(stage),out,ref);
        } else max_error=0;
        borrowed_basis1=nullptr; basis.clear(); return out;
    }
    CT component(const Stage &s, CT input, Ref &ref, int index, double &max_error) {
        const ReluPhaseRange phase("stage",index);
        borrowed_basis1=nullptr; basis.clear();
        scale_check(input,s.input_scale);
        basis.emplace(1,drop_owned(std::move(input),s.start));
        return component_body(s,ref,index,max_error);
    }
    CT component_borrowed(const Stage &s, const CT &input, Ref &ref, int index, double &max_error) {
        const ReluPhaseRange phase("stage",index);
        if(s.start!=0 || input.meta.q_count<static_cast<std::size_t>(entry_q))
            throw std::runtime_error("borrowed stage requires start==0 and entry_q alignment");
        borrowed_basis1=nullptr; basis.clear();
        scale_check(input,s.input_scale);
        borrowed_basis1=&input;
        struct BorrowGuard { const CT *&ptr; ~BorrowGuard(){ptr=nullptr;} } guard{borrowed_basis1};
        return component_body(s,ref,index,max_error);
    }
    CT tail_shifted(const CT &original, CT shifted, int work, int drops) {
        auto b=drop_owned(std::move(shifted),work);
        const bool joint=drops==2 &&
            (!relinearize_callback || relinearize_rescale_callback) &&
            use_relu_relin_rescale();
        if(joint) {
            auto raw=mul_q_prefix(original,b,work,true,false,false);
            CT out;
            if(relinearize_rescale_callback)relinearize_rescale_callback(raw,out);
            else eval.relinearize_rescale_x2_hybrid(raw,keys,out);
            if(observe) {
                CT relin,reference;
                if(relinearize_callback)relinearize_callback(raw,relin);
                else eval.relinearize(raw,keys,relin);
                eval.rescale_many(relin,reference,2);
                require_exact_ciphertexts(ctx,out,reference,"ReLU tail joint relin-rescale");
            }
            scale_check(out,40);
            return out;
        }
        return rescale(
            mul_q_prefix(original,b,work,true,false),work+drops,40);
    }
    CT tail(const CT &original, const CT &last, int work, int drops) {
        CT shifted; const auto &half=scalar(0.5,last,last.meta.scale); eval.add_plain(last,half,shifted);
        return tail_shifted(original,std::move(shifted),work,drops);
    }
    CT tail(const CT &original, CT &&last, int work, int drops) {
        const auto &half=scalar(0.5,last,last.meta.scale); eval.add_plain_inplace(last,half);
        return tail_shifted(original,std::move(last),work,drops);
    }
};
