// Bounded-lifetime, correctness-first ResNet20 diagnostic.
//
// The full application graph is evaluated on one continuously encrypted GPU
// state. Decoding is used only as an observer at named boundaries and is never
// fed back into the encrypted computation. The sole encryption API is scoped
// to the original image patches consumed by the unchanged encrypted stem.
#define POSEIDON_BOOTSTRAP_RELU_LIBRARY
#include "bootstrap_relu_precision.cpp"
#include "original_conv_reference.h"
#include "conv_probe_runtime.h"

#include <nvtx3/nvToolsExt.h>

#include <optional>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <iomanip>
#include <cstdint>
#include "poseidon/gpu/gpu_opt_flags.h"
#include <type_traits>
#ifdef POSEIDON_S2C_FIRST_ENABLE_TIMING
#include "gpu_activity_timing.h"
#include "cuda_graph_replay.h"
#endif

// Level layout of the ResNet20 chain (see entry_q in relu_precision.cpp):
//   POSEIDON_S2C_CONV_MERGED_MASK=1  convolutions place their output channels
//       with one merged mask level and run Q8 -> Q6. On the saved Q50 chain
//       the ReLU still ends at Q9 and the convolution drops that spare prime.
//   POSEIDON_S2C_SHORT_CHAIN=1  (needs the merged masks and the library Boot)
//       leaves the spare prime (saved index 8) out of the chain: Q50 -> Q49.
//       Every level above Q8 moves down by one and keeps its physical prime,
//       so the ReLU and Boot scale schedules are unchanged: input patches
//       Q31, stem and Boot output Q30, ReLU Q30 -> Q8, convolution Q8 -> Q6.
// Both are on by default (=0 restores the historical Q50 layout, for A/B).
// Left unset, the short chain also stays off where it cannot apply: with the
// merged masks off, with the degree-59 Boot (POSEIDON_S2C_LIBRARY_BOOT=0), or
// in the staged accuracy path; an explicit =1 there is an error. Runs once,
// before any fixture or context is built.
void configure_resnet20_levels(const std::string &mode) {
    // 0 or 1 from the environment; nullopt when unset.
    const auto setting=[](const char *name)->std::optional<bool> {
        const char *raw=std::getenv(name);
        if(!raw || !*raw)return std::nullopt;
        const std::string value(raw);
        if(value!="0" && value!="1")
            throw std::invalid_argument(std::string(name)+" must be 0 or 1");
        return value=="1";
    };
    conv_merged_masks=setting("POSEIDON_S2C_CONV_MERGED_MASK").value_or(true);
    const char *library=std::getenv("POSEIDON_S2C_LIBRARY_BOOT");
    const bool library_boot=!(library && std::string(library)=="0");
    const bool accuracy=mode=="--unsafe-accuracy-only";
    const auto requested=setting("POSEIDON_S2C_SHORT_CHAIN");
    if(requested.value_or(conv_merged_masks && library_boot && !accuracy)) {
        if(!conv_merged_masks)
            throw std::invalid_argument(
                "POSEIDON_S2C_SHORT_CHAIN=1 requires POSEIDON_S2C_CONV_MERGED_MASK=1");
        if(!library_boot)
            throw std::invalid_argument(
                "POSEIDON_S2C_SHORT_CHAIN=1 requires the library Boot");
        if(accuracy)
            throw std::invalid_argument(
                "POSEIDON_S2C_SHORT_CHAIN=1: the staged accuracy path still uses the degree-59 Boot");
        removed_q_prime=8;
        entry_q=30;
    }
    if(conv_input_q()>relu_output_q())
        throw std::logic_error("ResNet20 convolution starts above the ReLU output");
}

std::string resnet20_levels_summary() {
    return " chain_q="+std::to_string(chain_total_q)+
        " input_q="+std::to_string(entry_q+1)+
        " stem_output_q="+std::to_string(entry_q)+
        " relu_output_q="+std::to_string(relu_output_q())+
        " conv_input_q="+std::to_string(conv_input_q())+
        " conv_merged_masks="+(conv_merged_masks?"true":"false");
}

namespace network_probe {
namespace app=poseidon::benchmark::resnet20_gpu::core;
using Runtime=app::DiagnosticConvRuntime;
using Tensor=app::DiagnosticConvTensor;

struct DirectPlan {
    std::map<std::size_t,std::set<int>> rotations;
    std::map<std::string,int> counts;
};

struct OwnedActivation {
    CT ciphertext;
    Values reference;
};

Values pack_chw(const std::vector<double> &values,int h,int w,int c,int k) {
    if(values.size()!=static_cast<std::size_t>(h*w*c))
        throw std::runtime_error("CHW oracle shape mismatch");
    auto shape=app::make_shape(h,w,c,k,32768);
    if(shape.packs.size()!=1)throw std::runtime_error("network diagnostic expects one ciphertext per tensor");
    Values packed(32768);
    for(int channel=0;channel<c;++channel)for(int row=0;row<h;++row)for(int col=0;col<w;++col)
        packed[shape.slot_index(channel,row,col)]=values[(static_cast<std::size_t>(channel)*h+row)*w+col];
    return packed;
}

// q=0: the ReLU output level (Q9, or Q8 on the short chain).
Tensor tensor_from_host(const BaselineMetadata &m,const Values &packed,
    int h,int w,int c,int k,std::size_t q=0) {
    Runtime runtime(m);auto tensor=app::make_shape(h,w,c,k,32768);
    if(tensor.packs.size()!=1)throw std::runtime_error("host tensor unexpectedly spans ciphertexts");
    tensor.packs[0]=runtime.host(packed,q,std::exp2(40));return tensor;
}

Tensor tensor_from_device(const BaselineMetadata &m,CT ciphertext,
    int h,int w,int c,int k,const GpuGaloisKeysData &keys,GpuEvaluator &eval) {
    Runtime runtime(m,&eval,&keys);auto tensor=app::make_shape(h,w,c,k,32768);
    if(tensor.packs.size()!=1)throw std::runtime_error("GPU tensor unexpectedly spans ciphertexts");
    tensor.packs[0]=runtime.device(std::move(ciphertext));return tensor;
}

std::vector<int> rotation_union(const DirectPlan &plan) {
    std::set<int> all;for(const auto &[q,steps]:plan.rotations)all.insert(steps.begin(),steps.end());
    return {all.begin(),all.end()};
}

std::vector<std::size_t> rotation_levels(const DirectPlan &plan) {
    std::vector<std::size_t> levels;for(const auto &[q,steps]:plan.rotations)if(!steps.empty())levels.push_back(q);
    return levels;
}

template<class Function>
auto run_direct(const BaselineSession &s,const DirectPlan &plan,const std::string &label,Function &&function) {
    auto steps=rotation_union(plan);
    GpuGaloisKeysData keys;
    if(!steps.empty()) {
        keys=s.rotation_keys(steps);
        GpuUploader::prepare_key_views_for_q_counts(keys,rotation_levels(plan));
    }
    Runtime runtime(s.metadata,&s.eval,&keys);
    auto result=function(runtime);
    if(runtime.rotations!=plan.rotations || runtime.counts!=plan.counts)
        throw std::runtime_error(label+" GPU graph differs from CPU trace");
    gpu_check_cuda(cudaDeviceSynchronize(),("finish "+label+" before releasing direct keys").c_str());
    std::cout<<"NETWORK_DIRECT stage="<<label<<" rotations="<<steps.size();
    for(const auto &[name,count]:runtime.counts)std::cout<<' '<<name<<'='<<count;
    std::cout<<'\n';
    return result;
}

Tensor apply_conv(const Runtime &runtime,Tensor input,const ApplicationLayerFixture &layer) {
    if(input.h!=layer.input_h || input.w!=layer.input_w || input.c!=layer.input_channels)
        throw std::runtime_error("network convolution input shape mismatch");
    // A merged-mask convolution needs two levels (Q8 -> Q6). On the saved Q50
    // chain the ReLU still ends at Q9; its spare prime is dropped here.
    if(input.packs.size()!=1)throw std::runtime_error("network convolution expects one ciphertext");
    const auto conv_q=static_cast<std::size_t>(conv_input_q());
    if(input.packs[0].meta.q_count<conv_q)
        throw std::runtime_error("network convolution input is below its first level");
    if(input.packs[0].meta.q_count>conv_q)
        input.packs[0]=runtime.drop_to_q_count(input.packs[0],conv_q);
    auto output=app::conv2d_bn(input,layer.output_channels,layer.stride,3,3,
        layer.weights,layer.bn_scale,layer.bn_bias,runtime);
    if(runtime.conv_return_partial) {
        if(output.packs.size()!=1 || output.packs[0].meta.q_count!=conv_q)
            throw std::runtime_error("partial convolution changed its Q level");
        return output;
    }
    if(output.packs.size()!=1 || output.packs[0].meta.q_count!=6 ||
        std::abs(std::log2(output.packs[0].meta.scale)-40)>1e-7)
        throw std::runtime_error("network convolution did not produce Q6/scale40");
    return output;
}

DirectPlan trace_conv(const BaselineMetadata &m,const Values &input,
    const ApplicationLayerFixture &layer,int k,const Values &expected) {
    Runtime cpu(m);auto output=apply_conv(cpu,tensor_from_host(m,input,
        layer.input_h,layer.input_w,layer.input_channels,k),layer);
    if(compare_values("network/conv_SIMD_vs_CHW_oracle",*output.packs[0].values,expected)>1e-10)
        throw std::runtime_error("network convolution oracle mismatch");
    return {cpu.rotations,cpu.counts};
}

OwnedActivation relu_existing_q31(const BaselineSession &s,const ReluFixture &fixture,
    const CT &input,const Values &reference,const std::string &label) {
    if(input.meta.q_count!=static_cast<std::size_t>(entry_q))
        throw std::runtime_error(label+" ReLU input must be Q31 (entry_q)");
    s.replay.scale_check(input,40);
    const Values decoded=decoded_values(s.replay,input);
    double domain=0,imag=0;for(auto value:decoded) {
        domain=std::max(domain,double(std::abs(value)));
        imag=std::max(imag,double(std::abs(value.imag())));
    }
    if(!std::isfinite(domain) || domain>1)throw std::runtime_error(label+" ReLU input left [-1,1]");
    Ref real_reference;for(auto value:reference) {
        if(std::abs(value.imag())>1e-12)throw std::runtime_error(label+" oracle is not real");
        real_reference.push_back(value.real());
    }
    Values local=decoded,chain=reference;
    auto current=s.replay.drop(input,0);double stage_error=0,max_local=0;
    for(std::size_t i=0;i<fixture.stages.size();++i) {
        current=s.replay.component(fixture.stages[i],std::move(current),real_reference,i+1,stage_error);
        for(auto &value:local)value=plain_complex_node(*fixture.stages[i].tree,value);
        for(auto &value:chain)value=plain_complex_node(*fixture.stages[i].tree,value);
        max_local=std::max(max_local,s.replay.check(label+".relu_stage"+std::to_string(i+1)+"_local",current,local));
    }
    auto output=s.replay.tail(input,current,fixture.tail_work,fixture.tail_drop);
    Values original(reference.size());
    for(std::size_t i=0;i<reference.size();++i) {
        local[i]=decoded[i]*(local[i]+0.5L);
        chain[i]=reference[i]*(chain[i]+0.5L);
        original[i]=original_application_relu(double(reference[i].real()));
    }
    const double local_error=s.replay.check(label+".relu_local_final",output,local);
    const double boundary_error=s.replay.check(label+".relu_CHW_oracle",output,original);
    s.replay.scale_check(output,40);
    if(output.meta.q_count!=static_cast<std::size_t>(relu_output_q()) ||
        max_local>1e-5 || local_error>1e-5)
        throw std::runtime_error(label+" ReLU arithmetic guard failed");
    std::cout<<"NETWORK_RELU stage="<<label<<" domain="<<domain<<" max_imag="<<imag
        <<" local_max="<<std::max(max_local,local_error)<<" oracle_max="<<boundary_error
        <<" q="<<relu_output_q()<<" log_scale=40\n";
    return {std::move(output),std::move(original)};
}

OwnedActivation refresh_relu(const BaselineSession &s,const ReluFixture &fixture,
    const CT &input,const Values &reference,const std::string &label,
    BootstrapOfflineCache &offline_cache) {
    if(input.meta.q_count!=6)throw std::runtime_error(label+" bootstrap input must be Q6");
    std::optional<OwnedActivation> owned;
    const int rc=bootstrap_existing_ciphertext(s.metadata,s.eval,s.keys,s.replay,input,reference,
        s.rotation_keys,s.bootstrap_rotation_keys,[&](const BaselineContinuation &bootstrap) {
            return continue_to_relu(bootstrap,fixture,[&](const ReluContinuation &relu) {
                CT clone;s.eval.drop_modulus(relu.output,clone,relu.output.meta.parms_id);
                owned.emplace(OwnedActivation{std::move(clone),relu.original});
                return 0;
            });
        },&offline_cache);
    if(rc || !owned)throw std::runtime_error(label+" bootstrap/ReLU failed");
    gpu_check_cuda(cudaDeviceSynchronize(),("release "+label+" bootstrap temporaries").c_str());
    std::cout<<"NETWORK_REFRESH stage="<<label<<" bounded_lifetime=true q="<<relu_output_q()<<" log_scale=40\n";
    return std::move(*owned);
}

double check_boundary(const BaselineSession &s,const std::string &label,
    const CT &actual,const Values &expected,double &maximum,std::string &first_failure,
    double target=0.1) {
    const double error=s.replay.check("network/"+label,actual,expected);
    maximum=std::max(maximum,error);
    if((!std::isfinite(error) || error>target) && first_failure.empty())first_failure=label;
    std::cout<<"NETWORK_BOUNDARY stage="<<label<<" q="<<actual.meta.q_count
        <<" log_scale="<<std::log2(actual.meta.scale)<<" max_abs="<<error
        <<" target="<<target<<" result="<<(error<=target?"PASS":"FAIL")<<'\n';
    return error;
}

#ifdef POSEIDON_S2C_FIRST_ENABLE_TIMING
using ActivityTiming=poseidon::benchmark::s2c_first::GpuActivityTiming;

// An NVTX range "s2c/<label>" around every stage, so an nsys capture (taken
// with POSEIDON_S2C_CUPTI=0) can attribute kernels to the same categories as
// the CUPTI breakdown. Without a profiler attached NVTX calls are no-ops.
struct S2cNvtxRange {
    explicit S2cNvtxRange(const std::string &label) {
        nvtxRangePushA(("s2c/"+label).c_str());
    }
    ~S2cNvtxRange() {nvtxRangePop();}
};

template<class Function>
auto run_activity(ActivityTiming *timing,const std::string &label,Function &&function) {
    using Result=decltype(function());
    const S2cNvtxRange nvtx_range(label);
    if(!timing) {
        if constexpr(std::is_void_v<Result>) {function();return;}
        else return function();
    }
    timing->stage(label,true);
    try {
        if constexpr(std::is_void_v<Result>) {
            function();timing->stage(label,false);return;
        } else {
            Result result=function();timing->stage(label,false);return result;
        }
    } catch(...) {
        try {timing->stage(label,false);} catch(...) {}
        throw;
    }
}

CT evaluate_relu_no_observer(Replay &replay,const ReluFixture &fixture,const CT &input) {
    Ref unused;double stage_error=0;
    CT current;
    std::size_t index=0;
    if(!fixture.stages.empty() && fixture.stages[0].start==0 && relu_q_consumed!=22) {
        current=replay.component_borrowed(fixture.stages[0],input,unused,1,stage_error);
        index=1;
    } else {
        current=replay.drop(input,0);
    }
    for(;index<fixture.stages.size();++index)
        current=replay.component(fixture.stages[index],std::move(current),unused,index+1,stage_error);
    auto output=replay.tail(input,std::move(current),fixture.tail_work,fixture.tail_drop);
    replay.scale_check(output,40);
    if(output.meta.q_count!=static_cast<std::size_t>(relu_output_q()))
        throw std::runtime_error("prepared ReLU did not produce Q9 (entry_q-22)");
    return output;
}

void prepare_bootstrap_cpu(const BaselineMetadata &m,const CT &input,
    BootstrapOfflineCache &cache) {
    if(cache.stc_cpu)return;
    const auto nq=m.ctx.parameters_literal()->q().size();
    const double working_scale=std::exp2(45);
    const double c2s_scaling=m.poly.q_div()/(m.poly.k()*m.poly.sc_fac()*m.poly.q_diff());
    HomomorphicDFTMatrixLiteral stc_literal(
        poseidon::decode,16,15,5,{1,1,1},true,1,false,1);
    HomomorphicDFTMatrixLiteral cts_literal(
        poseidon::encode,16,15,nq-1,{1,1,1},true,c2s_scaling,false,1);
    cache.stc_cpu=std::make_unique<LinearMatrixGroup>();
    cache.cts_cpu=std::make_unique<LinearMatrixGroup>();
    stc_literal.create_dynamic(*cache.stc_cpu,m.encoder,input.meta.scale,
        working_scale,working_scale);
    cts_literal.create_dynamic(*cache.cts_cpu,m.encoder,working_scale,
        working_scale,working_scale);
    std::set<int> rotations{0};
    rotations.insert(cache.stc_cpu->rot_index().begin(),cache.stc_cpu->rot_index().end());
    rotations.insert(cache.cts_cpu->rot_index().begin(),cache.cts_cpu->rot_index().end());
    cache.rotations.assign(rotations.begin(),rotations.end());
    std::cout<<"CONTINUOUS_PREPARE_BOOTSTRAP matrices=ready rotations="<<cache.rotations.size()<<'\n';
}

struct ContinuousGraphPlans {
    std::vector<DirectPlan> convolutions;
    std::vector<std::optional<DirectPlan>> shortcuts;
    DirectPlan head;
    std::map<std::size_t,std::set<int>> rotations;

    ContinuousGraphPlans(const BaselineMetadata &m,
        const ApplicationNetworkFixture &fixture) {
        auto merge=[&](const DirectPlan &plan) {
            for(const auto &[q,steps]:plan.rotations)
                rotations[q].insert(steps.begin(),steps.end());
        };
        int h=32,w=32,c=16,k=1;
        shortcuts.resize(fixture.blocks.size());
        for(std::size_t index=0;index<fixture.blocks.size();++index) {
            const auto &block=fixture.blocks[index];
            const int next_h=h/block.conv1.stride,next_w=w/block.conv1.stride;
            const int next_k=k*block.conv1.stride;
            convolutions.push_back(trace_conv(m,pack_chw(block.input,h,w,c,k),
                block.conv1,k,pack_chw(block.conv1_output,next_h,next_w,
                    block.conv1.output_channels,next_k)));
            merge(convolutions.back());
            convolutions.push_back(trace_conv(m,pack_chw(block.act1_output,
                next_h,next_w,block.conv1.output_channels,next_k),block.conv2,
                next_k,pack_chw(block.conv2_output,next_h,next_w,
                    block.conv2.output_channels,next_k)));
            merge(convolutions.back());
            if(block.option_a_shortcut) {
                Runtime cpu(m);(void)app::downsample_shortcut(tensor_from_host(
                    m,pack_chw(block.input,h,w,c,k),h,w,c,k),cpu);
                shortcuts[index]=DirectPlan{cpu.rotations,cpu.counts};
                merge(*shortcuts[index]);
            }
            h=next_h;w=next_w;c=block.conv2.output_channels;k=next_k;
        }
        Runtime cpu(m);auto tensor=tensor_from_host(m,pack_chw(
            fixture.blocks.back().output,h,w,c,k),h,w,c,k);
        auto features=app::global_average_pool(tensor,40,cpu);
        (void)app::fully_connected(features,64,fixture.linear_weight,
            fixture.linear_bias,10,cpu);
        head={cpu.rotations,cpu.counts};merge(head);
    }

    std::vector<int> steps() const {
        std::set<int> all;for(const auto &[q,at_level]:rotations) {
            (void)q;all.insert(at_level.begin(),at_level.end());
        }
        return {all.begin(),all.end()};
    }
    std::vector<std::size_t> levels() const {
        std::vector<std::size_t> result;
        for(const auto &[q,steps]:rotations)if(!steps.empty())result.push_back(q);
        return result;
    }
};

class ContinuousBootstrap {
    static constexpr std::size_t default_c2s_baby_tile=8;
    const BaselineSession &s;
    GpuGaloisKeysData rotations;
    BootstrapOfflineCache cpu;
    GpuLinearMatrixGroupQP stc,cts;
    GpuBootstrapData data;
    GpuPlaintextData minus_i,plus_i;
    GpuDoubleHoistWorkspace stc_workspace,cts_workspace;
    GpuBootstrapWorkspace evalmod_workspace;
    double alpha=1;
    // By default (POSEIDON_S2C_LIBRARY_BOOT unset or 1) GpuEvaluator::bootstrap
    // runs the GPU library's S2C-first profile (the one the Runtime adapter
    // uses) instead of the degree-59 stages below (POSEIDON_S2C_LIBRARY_BOOT=0):
    // same Q6/2^40 -> Q31/2^40 contract, with
    // the sparse ephemeral secret and the low-degree EvalMod. The defaults are
    // the measured degree-22 / DA3 / K=12 / h=32 profile; each can be set with
    // POSEIDON_S2C_BOOT_{DEGREE,DOUBLE_ANGLE,K,LOG_SPLIT,FULL_COEFFICIENTS,SPARSE_H}.
    std::optional<GpuBootstrapProfile> library;
    GpuBootstrapWorkspace library_workspace;
    GpuResNet20ManualOptions library_options;
    bool q43_real_only = false;

    static std::uint32_t environment_u32(const char *name,std::uint32_t fallback) {
        const char *raw=std::getenv(name);
        if(!raw || !*raw)return fallback;
        char *end=nullptr;const auto value=std::strtoul(raw,&end,10);
        if(!end || *end!='\0')
            throw std::invalid_argument(std::string(name)+" must be an unsigned integer");
        return static_cast<std::uint32_t>(value);
    }

    static double environment_double(const char *name,double fallback) {
        const char *raw=std::getenv(name);
        if(!raw || !*raw)return fallback;
        char *end=nullptr;const double value=std::strtod(raw,&end);
        if(!end || *end!='\0' || !std::isfinite(value))
            throw std::invalid_argument(std::string(name)+" must be a finite number");
        return value;
    }

    void prepare_library() {
        const auto &parameters = *s.metadata.ctx.parameters_literal();
        q43_real_only = parameters.q().size() == poseidon::agent22::q_primes.size();
        if (q43_real_only) {
            const auto same_prime = [](const auto &modulus, auto expected) {
                return modulus.value() == expected;
            };
            if (entry_q != 24 || parameters.p().size() != poseidon::agent22::p_primes.size() ||
                !std::equal(parameters.q().begin(), parameters.q().end(),
                            poseidon::agent22::q_primes.begin(), same_prime) ||
                !std::equal(parameters.p().begin(), parameters.p().end(),
                            poseidon::agent22::p_primes.begin(), same_prime))
                throw std::invalid_argument("Agent22 real-only requires its pinned Q43/P22 chain and Q24 output");
            library_options.sine_degree = 22;
            library_options.double_angle = 3;
            library_options.k = 12;
            library_options.log_split = 2;
            library_options.full_coefficients = true;
            library_options.sparse_secret_hamming_weight = 32;
            library_options.target_output_q = 24;
            library_options.level_special_modulus = GpuResNet20ManualOptions::LevelSpecialModulus::Secure;
            library_options.dnum1_max_q = poseidon::agent22::q43_single_digit_max_q;
            library_options.secure_modulus_bits = poseidon::agent22::pq_budget_bits;
        } else {
            library_options.sine_degree=environment_u32("POSEIDON_S2C_BOOT_DEGREE",22);
            library_options.double_angle=environment_u32("POSEIDON_S2C_BOOT_DOUBLE_ANGLE",3);
            library_options.k=environment_u32("POSEIDON_S2C_BOOT_K",12);
            library_options.log_split=environment_u32("POSEIDON_S2C_BOOT_LOG_SPLIT",2);
            library_options.full_coefficients=
                environment_u32("POSEIDON_S2C_BOOT_FULL_COEFFICIENTS",1)!=0;
            library_options.sparse_secret_hamming_weight=
                environment_u32("POSEIDON_S2C_BOOT_SPARSE_H",32);
            library_options.working_log_scale=
                environment_double("POSEIDON_S2C_BOOT_LOG_SCALE",45.0);
            library_options.c2s_log_scale=
                environment_double("POSEIDON_S2C_C2S_LOG_SCALE",0.0);
            library_options.s2c_log_scale=
                environment_double("POSEIDON_S2C_S2C_LOG_SCALE",45.0);
            library_options.target_output_q=static_cast<std::uint32_t>(entry_q);
            // POSEIDON_S2C_BOOT_LEVEL_P: 0 = the context's P for every Boot switch,
            // 1 = performance, the default (dnum 2, P = ceil(q/2); P = q up to
            // POSEIDON_S2C_BOOT_DNUM1_MAX_Q; -84 ms on the 4090), 2 = secure
            // (smallest dnum with log2(Q_q) + log2(P) <= POSEIDON_S2C_BOOT_SECURE_BITS,
            // default 1772; its high-dnum CtS keys need ~5 GB more than a 24 GB card has).
            const auto level_p=environment_u32("POSEIDON_S2C_BOOT_LEVEL_P",1);
            if(level_p>2)throw std::invalid_argument("POSEIDON_S2C_BOOT_LEVEL_P must be 0, 1 or 2");
            library_options.level_special_modulus=
                static_cast<GpuResNet20ManualOptions::LevelSpecialModulus>(level_p);
            library_options.dnum1_max_q=environment_u32("POSEIDON_S2C_BOOT_DNUM1_MAX_Q",9);
            library_options.secure_modulus_bits=environment_u32("POSEIDON_S2C_BOOT_SECURE_BITS",1772);
        }
        library=s.manual_boot_profile(library_options,0);
        if (q43_real_only) {
            std::cout << "APP_BOOT_SELECTED " << implementation()
                      << " explicit_real_only=1 source=6157b3f" << std::endl;
        }
        const auto &boot=library->bootstrap_data;
        if(!boot.slot_to_coeff_first || boot.input_q_count!=6 ||
            !library->relin_keys || !library->galois_keys)
            throw std::logic_error("library Boot profile is not the S2C-first Q6 profile");
        library_workspace.coeff_to_slot_double_hoist.baby_tile_size=default_c2s_baby_tile;
        const auto stc_compression=compressed_qp_stats(boot.slot_to_coeff_matrix_qp);
        const auto cts_compression=compressed_qp_stats(boot.coeff_to_slot_matrix_qp);
        const auto full_words=stc_compression.full_words+cts_compression.full_words;
        const auto compact_words=
            stc_compression.compact_words+cts_compression.compact_words;
        if(!stc_compression.exact || !cts_compression.exact ||
            !compact_words || compact_words>=full_words)
            throw std::logic_error("library Boot QP plaintexts are not exactly compressed");
        std::cout<<"BOOTSTRAP_QP_COMPRESSION enabled=true exact=true"
            <<" stc_diagonals="<<stc_compression.diagonals
            <<" cts_diagonals="<<cts_compression.diagonals
            <<" full_MiB="<<double(full_words*sizeof(GpuWord))/(1ULL<<20)
            <<" compact_MiB="<<double(compact_words*sizeof(GpuWord))/(1ULL<<20)
            <<" ratio="<<double(full_words)/compact_words<<'\n';
        std::cout<<"CONTINUOUS_PREPARE_BOOTSTRAP implementation="<<implementation()
            <<" degree="<<library_options.sine_degree
            <<" double_angle="<<library_options.double_angle
            <<" k="<<library_options.k
            <<" log_split="<<library_options.log_split
            <<" full_coefficients="<<(library_options.full_coefficients?"true":"false")
            <<" sparse_secret_h="<<library_options.sparse_secret_hamming_weight
            <<" stc_diagonals="<<stc_compression.diagonals
            <<" cts_diagonals="<<cts_compression.diagonals
            <<" evalmod_q_out="<<boot.eval_mod.output_q_count<<'\n';
    }
public:
    // The library degree-22 Boot is the default; POSEIDON_S2C_LIBRARY_BOOT=0
    // selects the application's historical degree-59 Boot.
    static bool library_boot_requested() {
        const char *raw=std::getenv("POSEIDON_S2C_LIBRARY_BOOT");
        if(!raw || !*raw)return true;
        const std::string value(raw);
        if(value!="0" && value!="1")
            throw std::invalid_argument("POSEIDON_S2C_LIBRARY_BOOT must be 0 or 1");
        return value=="1";
    }
    bool library_boot() const {return library.has_value();}
    const GpuBootstrapData &profile_data() const {return library.value().bootstrap_data;}
    const GpuResNet20ManualOptions &profile_options() const {return library_options;}
    void set_parallel_evalmod(decltype(GpuBootstrapWorkspace::parallel_eval_mod) schedule) {
        if(!library)throw std::invalid_argument("parallel EvalMod requires library Boot");
        library_workspace.parallel_eval_mod=std::move(schedule);
    }
    void set_parallel_prefix(decltype(GpuBootstrapWorkspace::begin_parallel_bootstrap) schedule) {
        if(!library)throw std::invalid_argument("parallel prefix requires library Boot");
        library_workspace.begin_parallel_bootstrap=std::move(schedule);
    }
    void set_parallel_linear(decltype(GpuDoubleHoistWorkspace::parallel_matrix) schedule) {
        if(!library)throw std::invalid_argument("parallel linear transform requires library Boot");
        library_workspace.coeff_to_slot_double_hoist.parallel_matrix=schedule;
        library_workspace.slot_to_coeff_double_hoist.parallel_matrix=std::move(schedule);
    }
    std::string implementation() const {
        if(!library)return "application_degree59";
        if(q43_real_only)return "s2c-first-degree22-da3-q43-dnum4-real-only";
        return "library_degree"+std::to_string(library_options.sine_degree)+
            "_k"+std::to_string(library_options.k)+
            "_h"+std::to_string(library_options.sparse_secret_hamming_weight);
    }

    explicit ContinuousBootstrap(const BaselineSession &session):s(session) {
        if(library_boot_requested()) {prepare_library();return;}
        if (s.metadata.ctx.parameters_literal()->q().size() == poseidon::agent22::q_primes.size())
            throw std::invalid_argument("Q43 inference requires the bounded single-real bootstrap");
        // The Q50/P25 C2S matrices have eight baby steps per stage.  Keeping
        // all eight in one tile removes the second Q/P accumulator pass.
        // Only stage 1 has <=4 giant groups and uses the fused KeySwitch/MAC;
        // stages 2/3 have eight groups and retain separate KeySwitch and MAC.
        // QP plaintext compression leaves ample
        // resident-pool headroom for the larger temporary tile.  The generic
        // library default remains unchanged; an explicit environment setting
        // can still override this application-local choice for A/B testing.
        cts_workspace.baby_tile_size=default_c2s_baby_tile;
        CT metadata_input;metadata_input.meta.q_count=6;
        metadata_input.meta.scale=std::exp2(40);
        prepare_bootstrap_cpu(s.metadata,metadata_input,cpu);
        rotations=s.bootstrap_rotation_keys(cpu.rotations);
        const auto nq=s.metadata.ctx.parameters_literal()->q().size();
        GpuUploader::prepare_key_views_for_q_counts(
            rotations,{4,5,6,nq-4,nq-2,nq-1,nq,s.metadata.native_plan.output_q_count});
        // DFT diagonals have exact power-of-two periods in bit-reversed NTT
        // order.  Keep only one period per QP limb; the uploader verifies the
        // reconstructed Q and P residues before this public material can be
        // used by the online path.
        stc=GpuUploader::upload_linear_matrix_group_qp(
            *cpu.stc_cpu,s.metadata.ctx,0,1,true);
        cts=GpuUploader::upload_linear_matrix_group_qp(
            *cpu.cts_cpu,s.metadata.ctx,0,1,true);
        const auto stc_compression=compressed_qp_stats(stc);
        const auto cts_compression=compressed_qp_stats(cts);
        if(stc_compression.diagonals!=matrix_plaintext_count(*cpu.stc_cpu) ||
            cts_compression.diagonals!=matrix_plaintext_count(*cpu.cts_cpu) ||
            !stc_compression.exact || !cts_compression.exact)
            throw std::logic_error(
                "continuous bootstrap QP plaintext compression contract failed");
        const auto full_words=stc_compression.full_words+cts_compression.full_words;
        const auto compact_words=
            stc_compression.compact_words+cts_compression.compact_words;
        if(!compact_words || compact_words>=full_words)
            throw std::logic_error(
                "continuous bootstrap QP plaintexts did not compress");
        std::cout<<"BOOTSTRAP_QP_COMPRESSION enabled=true exact=true"
            <<" stc_diagonals="<<stc_compression.diagonals
            <<" cts_diagonals="<<cts_compression.diagonals
            <<" full_MiB="<<double(full_words*sizeof(GpuWord))/(1ULL<<20)
            <<" compact_MiB="<<double(compact_words*sizeof(GpuWord))/(1ULL<<20)
            <<" ratio="<<double(full_words)/compact_words<<'\n';
        FoldSpec fold(s.metadata);alpha=fold.alpha;data.eval_mod=fold.upload(s.metadata,&s.keys);
        Plaintext host_minus_i,host_plus_i;
        s.metadata.encoder.encode(std::complex<double>(0,-1),s.metadata.c2s_id,1,host_minus_i);
        s.metadata.encoder.encode(std::complex<double>(0,1),
            data.eval_mod.output_parms_id,1,host_plus_i);
        minus_i=GpuUploader::upload_plaintext(host_minus_i,0);
        plus_i=GpuUploader::upload_plaintext(host_plus_i,0);
        std::cout<<"CONTINUOUS_PREPARE_BOOTSTRAP rotations="<<cpu.rotations.size()
            <<" stc_diagonals="<<matrix_plaintext_count(*cpu.stc_cpu)
            <<" cts_diagonals="<<matrix_plaintext_count(*cpu.cts_cpu)
            <<" evalmod_q_out="<<data.eval_mod.output_q_count<<'\n';
    }

    CT run(const CT &encrypted_input,ActivityTiming *timing) {
        const auto &m=s.metadata;const auto &ctx=m.ctx;auto &eval=s.eval;
        const auto nq=ctx.parameters_literal()->q().size();
        const double working_scale=std::exp2(45);
        const double preparation_target=std::exp2(
            std::round(std::log2(ctx.crt_context()->q0()/32)));
        if(encrypted_input.meta.q_count!=6)
            throw std::runtime_error("continuous bootstrap input must be Q6");
        if(library) {
            CT refreshed;
            run_activity(timing,"bootstrap.library",[&]{
                eval.bootstrap(encrypted_input,library->bootstrap_data,
                    *library->relin_keys,*library->galois_keys,
                    library_workspace,refreshed,
                    q43_real_only || poseidon::gpu::opt_flag(poseidon::gpu::OptFlag::BootRealOnly));
            });
            s.replay.scale_check(refreshed,40);
            if(refreshed.meta.q_count!=static_cast<std::size_t>(entry_q))
                throw std::runtime_error("unexpected library bootstrap output Q for this ReLU fixture");
            return refreshed;
        }
        CT stc_out,prepared,raised,real,imag,eval_real,eval_imag;
        run_activity(timing,"bootstrap.S2C",[&]{
            eval.dft_double_hoist(encrypted_input,stc,rotations,
                stc_workspace,stc_out);
        });
        run_activity(timing,"bootstrap.prepare",[&]{
            prepare_modraise_at_q0(eval,stc_out,prepared,
                ctx.crt_context()->parms_id_map().at(1),preparation_target);
        });
        run_activity(timing,"bootstrap.ModRaise",[&]{
            eval.raise_modulus(prepared,raised);
        });
        raised.meta.scale=working_scale;
        run_activity(timing,"bootstrap.C2S",[&]{
            eval.coeff_to_slot_double_hoist(raised,cts,minus_i,rotations,
                cts_workspace,real,imag);
        });
        run_activity(timing,"bootstrap.EvalMod",[&]{
            eval.eval_mod_high_precision(real,data,s.keys,evalmod_workspace,eval_real);
        });
        run_activity(timing,"bootstrap.EvalMod",[&]{
            eval.eval_mod_high_precision(imag,data,s.keys,evalmod_workspace,eval_imag);
        });
        CT scaled_imag,combined,half,conjugated,output;
        run_activity(timing,"bootstrap.recombine",[&]{
            eval.multiply_plain(eval_imag,plus_i,scaled_imag);
            eval.add(eval_real,scaled_imag,combined);
            eval.multiply_scalar(combined,16,half);
            eval.conjugate(half,rotations,conjugated);
            eval.add(half,conjugated,output);
        });
        output.meta.scale*=alpha;
        s.replay.scale_check(output,40);
        if(output.meta.q_count!=static_cast<std::size_t>(entry_q))
            throw std::runtime_error("continuous bootstrap output must be Q31 (entry_q)");
        return output;
    }

    std::size_t stc_baby_tile_size() const {
        return stc_active().baby_tile_size;
    }
    std::size_t c2s_baby_tile_size() const {
        return cts_active().baby_tile_size;
    }
    std::size_t c2s_matrix_count() const {
        return cts_active().matrix_counts.size();
    }
    std::size_t c2s_tile_batches() const {
        std::size_t result=0;
        for(const auto &counts:cts_active().matrix_counts)
            result+=counts.baby_tile_count;
        return result;
    }

private:
    const GpuDoubleHoistWorkspace &stc_active() const {
        return library?library_workspace.slot_to_coeff_double_hoist:stc_workspace;
    }
    const GpuDoubleHoistWorkspace &cts_active() const {
        return library?library_workspace.coeff_to_slot_double_hoist:cts_workspace;
    }

    struct QpCompressionStats {
        std::size_t diagonals=0,full_words=0,compact_words=0;
        bool exact=true;
    };

    static QpCompressionStats compressed_qp_stats(
        const GpuLinearMatrixGroupQP &group) {
        QpCompressionStats result;
        for(const auto &matrix:group.data()) {
            if(!matrix.plain_vec_qp.empty() ||
                !matrix.plan.compressed_plaintexts ||
                matrix.plan.terms.size()!=matrix.compressed_plain_vec_qp.size() ||
                matrix.plan.diagonal_periods.size()!=matrix.plan.terms.size())
                throw std::logic_error(
                    "continuous bootstrap compressed QP matrix plan is inconsistent");
            for(const auto &[diagonal,plain]:matrix.compressed_plain_vec_qp) {
                (void)diagonal;
                if(!plain.meta.degree || !plain.meta.p_count || !plain.period ||
                    plain.period>plain.meta.degree ||
                    (plain.period&(plain.period-1)) ||
                    !plain.exact_device_reconstruction)
                    throw std::logic_error(
                        "continuous bootstrap compressed QP plaintext is not exact");
                ++result.diagonals;
                result.full_words+=plain.full_word_count();
                result.compact_words+=plain.compact_word_count();
                result.exact=result.exact&&plain.exact_device_reconstruction;
            }
        }
        return result;
    }

    static std::size_t matrix_plaintext_count(const LinearMatrixGroup &group) {
        std::size_t result=0;
        for(const auto &matrix:group.data())result+=matrix.plain_vec.size();
        return result;
    }
};

// The Q43 application uses one digit for all its evaluation keys up through Q24.
bool application_dnum1_enabled() {
    static const bool enabled=[] {
        const char *raw=std::getenv("POSEIDON_S2C_APP_DNUM1");
        return !(raw && *raw && std::string(raw)=="0");
    }();
    return enabled;
}

class FixedDnum2ApplicationKeys {
    const BaselineSession &s;
    std::map<std::size_t,std::unique_ptr<ApplicationKeySwitchRuntime>> rotations;
    std::map<std::size_t,std::unique_ptr<ApplicationKeySwitchRuntime>> relin_by_p;
    std::map<std::size_t,std::size_t> relin_q_to_p;
    bool prepared=false;

    static bool dnum1_enabled() {return application_dnum1_enabled();}
    static std::size_t dnum1_max_q() {
        static const std::size_t limit=[] {
            const char *raw=std::getenv("POSEIDON_S2C_APP_DNUM1_MAX_Q");
            if(!raw || !*raw)return std::size_t{24};
            char *end=nullptr;const auto value=std::strtoull(raw,&end,10);
            if(end==raw || *end!='\0' || value<2 || value>25)
                throw std::invalid_argument("POSEIDON_S2C_APP_DNUM1_MAX_Q must be in [2, 25]");
            return static_cast<std::size_t>(value);
        }();
        return limit;
    }
    static std::size_t p_for_q(std::size_t q) {
        if(dnum1_enabled() && q>=2 && q<=dnum1_max_q())return q;
        return std::max<std::size_t>(2,(q+1)/2);
    }
    static bool dnum_allowed(std::size_t q,std::size_t p) {
        const auto dnum=(q+p-1)/p;
        return dnum==2 || (dnum1_enabled() && dnum==1);
    }
    // Relinearization keys are shared per P: the context covers the largest
    // level that needs this P (2P for dnum=2 levels, P for dnum=1 levels).
    std::size_t relin_context_q(std::size_t p,std::size_t global_q) const {
        bool needs_two_digits=false;
        for(auto q:relin_q_counts_for_p.at(p))needs_two_digits|=q>p;
        return needs_two_digits?std::min(global_q,2*p):p;
    }
    std::map<std::size_t,std::vector<std::size_t>> relin_q_counts_for_p;
    static std::size_t key_payload_bytes(std::size_t q,std::size_t p,
        std::size_t key_count) {
        const std::size_t dnum=(q+p-1)/p;
        return key_count*dnum*2*(q+p)*(std::size_t(1)<<16)*sizeof(GpuWord);
    }
    static std::size_t active_parameter_ntt_bytes(std::size_t q,std::size_t p) {
        constexpr std::size_t large_ntt_arrays=7;
        return large_ntt_arrays*(q+p)*(std::size_t(1)<<16)*sizeof(GpuWord);
    }
    static std::size_t actual_key_bytes(const GpuEvaluationKeyData &keys) {
        std::size_t bytes=0;
        for(const auto &field:keys.fields_)bytes+=field.size()*sizeof(GpuWord);
        return bytes;
    }
    static void collect_node_relin_levels(const Node &node,std::set<std::size_t> &levels,
        bool joint_only=false) {
        if(node.type=="combine") {
            if(!joint_only || node.output-node.work==2)levels.insert(entry_q-node.work);
            collect_node_relin_levels(*node.quotient,levels,joint_only);
            collect_node_relin_levels(*node.remainder,levels,joint_only);
        }
    }
    static std::set<std::size_t> relin_levels(const ReluFixture &fixture) {
        std::set<std::size_t> levels;
        for(const auto &stage:fixture.stages) {
            for(const auto &basis:stage.basis)levels.insert(entry_q-basis.work);
            collect_node_relin_levels(*stage.tree,levels);
        }
        levels.insert(entry_q-fixture.tail_work);
        return levels;
    }
    void verify_compatible(const ApplicationKeySwitchRuntime &runtime,
        std::size_t active_q) const {
        const auto primary=s.metadata.ctx.crt_context()->parms_id_map().at(active_q-1);
        const auto local=runtime.context.crt_context()->parms_id_map().at(active_q-1);
        if(primary!=local)throw std::logic_error(
            "level-aware application Q context is incompatible with ciphertext");
    }

public:
    explicit FixedDnum2ApplicationKeys(const BaselineSession &session):s(session) {}
    static std::size_t special_modulus_count(std::size_t q) {return p_for_q(q);}

    void prepare(const std::map<std::size_t,std::set<int>> &rotation_plan,
        const ReluFixture &relu) {
        if(prepared || rotation_plan.empty())
            throw std::logic_error("application KeySwitch plan is invalid or already prepared");
        const auto global_p=s.metadata.ctx.parameters_literal()->p().size();
        const auto global_q=s.metadata.ctx.parameters_literal()->q().size();
        const auto relin_plan=relin_levels(relu);
        std::set<std::size_t> relin_p_counts;
        std::map<std::size_t,std::vector<std::size_t>> relin_q_counts_by_p;
        std::size_t planned_rotation_bytes=0,planned_relin_bytes=0;
        std::size_t planned_parameter_ntt_bytes=0;
        for(const auto &[q,steps]:rotation_plan) {
            const auto p=p_for_q(q);
            if(p>global_p+global_q-q || !dnum_allowed(q,p) || steps.empty())
                throw std::logic_error("rotation plan cannot preserve the application dnum");
            const auto bytes=key_payload_bytes(q,p,steps.size());
            planned_rotation_bytes+=bytes;
            planned_parameter_ntt_bytes+=active_parameter_ntt_bytes(q,p);
            std::cout<<"APPLICATION_KEY_PLAN kind=rotation q="<<q<<" p="<<p
                <<" dnum="<<(q+p-1)/p<<" keys="<<steps.size()
                <<" payload_MiB="<<double(bytes)/(1ULL<<20)<<'\n';
        }
        for(auto q:relin_plan) {
            const auto p=p_for_q(q);
            if(p>global_p+global_q-q || !dnum_allowed(q,p))
                throw std::logic_error("relinearization plan cannot preserve the application dnum");
            relin_q_to_p.emplace(q,p);relin_p_counts.insert(p);
            relin_q_counts_by_p[p].push_back(q);
            planned_parameter_ntt_bytes+=active_parameter_ntt_bytes(q,p);
        }
        relin_q_counts_for_p=relin_q_counts_by_p;
        std::set<std::size_t> joint_levels;
        const char *sweep=std::getenv("POSEIDON_OPT_SWEEP");
        const bool prepare_joint=use_relu_relin_rescale() ||
            (sweep && std::string(sweep).find("POSEIDON_RELU_RELIN_RESCALE=1")!=std::string::npos);
        if(prepare_joint) {
            for(const auto &stage:relu.stages) {
                // Paired basis relin-rescale may also drop two primes (drop_cnt
                // == 2 in relu_precision.cpp); it needs the Q-2 parameter level
                // too. The Q43 ReLU schedule has no such basis term, the Q49/Q50
                // one does.
                for(const auto &basis:stage.basis)
                    if(basis.output-basis.work==2)joint_levels.insert(entry_q-basis.work);
                collect_node_relin_levels(*stage.tree,joint_levels,true);
            }
            if(relu.tail_drop==2)joint_levels.insert(entry_q-relu.tail_work);
        }
        auto parameter_q_counts_by_p=relin_q_counts_by_p;
        std::size_t extra_parameter_levels=0;
        for(auto &[p,levels]:parameter_q_counts_by_p) {
            for(auto q:relin_q_counts_by_p.at(p)) {
                if(q>=2)levels.push_back(q-1);
                if(q>=3 && joint_levels.count(q))levels.push_back(q-2);
            }
            std::sort(levels.begin(),levels.end());
            levels.erase(std::unique(levels.begin(),levels.end()),levels.end());
            for(auto q:levels)if(std::find(relin_q_counts_by_p.at(p).begin(),
                relin_q_counts_by_p.at(p).end(),q)==relin_q_counts_by_p.at(p).end()) {
                planned_parameter_ntt_bytes+=active_parameter_ntt_bytes(q,p);
                ++extra_parameter_levels;
            }
        }
        for(auto p:relin_p_counts) {
            const auto context_q=relin_context_q(p,global_q);
            planned_relin_bytes+=key_payload_bytes(context_q,p,1);
        }
        const auto old_global_rotation_bytes=key_payload_bytes(global_q,global_p,109);
        const auto planned_total=planned_rotation_bytes+planned_relin_bytes;
        std::cout<<"APPLICATION_KEY_PREFLIGHT old_global_rotation_MiB="
            <<double(old_global_rotation_bytes)/(1ULL<<20)
            <<" level_rotation_MiB="<<double(planned_rotation_bytes)/(1ULL<<20)
            <<" level_relin_MiB="<<double(planned_relin_bytes)/(1ULL<<20)
            <<" level_total_MiB="<<double(planned_total)/(1ULL<<20)
            <<" active_parameter_ntt_MiB="
            <<double(planned_parameter_ntt_bytes)/(1ULL<<20)
            <<" resident=true swaps=false\n";
        if(planned_total>=old_global_rotation_bytes)
            throw std::runtime_error(
                "level-aware application keys do not fit the replaced global-key budget");

        for(const auto &[q,steps]:rotation_plan) {
            const auto p=p_for_q(q);
            std::vector<int> level_steps(steps.begin(),steps.end());
            auto runtime=s.application_keyswitch(q,p,{q},level_steps,false,0);
            verify_compatible(*runtime,q);
            if(runtime->effective_dnum!=(q+p-1)/p)
                throw std::logic_error("rotation runtime effective dnum changed");
            rotations.emplace(q,std::move(runtime));
        }
        for(auto p:relin_p_counts) {
            const auto context_q=relin_context_q(p,global_q);
            auto runtime=s.application_keyswitch(
                context_q,p,parameter_q_counts_by_p.at(p),{},true,0);
            if(runtime->effective_dnum!=(context_q+p-1)/p)
                throw std::logic_error("relinearization runtime effective dnum changed");
            relin_by_p.emplace(p,std::move(runtime));
        }
        for(const auto &[q,p]:relin_q_to_p)verify_compatible(*relin_by_p.at(p),q);

        std::size_t actual_rotation_bytes=0,actual_relin_bytes=0;
        for(const auto &[q,runtime]:rotations) {
            (void)q;actual_rotation_bytes+=actual_key_bytes(runtime->gpu_galois_keys);
        }
        for(const auto &[p,runtime]:relin_by_p) {
            (void)p;actual_relin_bytes+=actual_key_bytes(runtime->gpu_relin_keys);
        }
        if(actual_rotation_bytes!=planned_rotation_bytes ||
            actual_relin_bytes!=planned_relin_bytes)
            throw std::logic_error("application evaluation-key payload differs from preflight");
        std::cout<<"APPLICATION_KEYS_READY rotation_levels="<<rotations.size()
            <<" relin_levels="<<relin_q_to_p.size()
            <<" relin_contexts="<<relin_by_p.size()
            <<" parameter_levels="<<rotations.size()+relin_q_to_p.size()+extra_parameter_levels
            <<" joint_rescale_extra_parameter_levels="<<extra_parameter_levels
            <<" payload_MiB="<<double(actual_rotation_bytes+actual_relin_bytes)/(1ULL<<20)
            <<" dnum="<<(dnum1_enabled()?"1_upto_q"+std::to_string(dnum1_max_q())+"_else_2":std::string("2"))
            <<" resident=true swaps=false\n";
        prepared=true;
    }

    Runtime::RotationBackend rotation_backend(std::size_t q) {
        if(!prepared)throw std::logic_error("application KeySwitch keys are not prepared");
        auto found=rotations.find(q);
        if(found==rotations.end())
            throw std::logic_error("no level-aware rotation runtime for ciphertext Q");
        auto &runtime=*found->second;
        return {runtime.gpu_evaluator.get(),&runtime.gpu_galois_keys,
            &runtime.rotate_many_workspace};
    }

    void relinearize(const CT &source,CT &destination) {
        if(!prepared)throw std::logic_error("application KeySwitch keys are not prepared");
        auto planned=relin_q_to_p.find(source.meta.q_count);
        if(planned==relin_q_to_p.end())
            throw std::logic_error("unplanned application relinearization Q level");
        auto &runtime=*relin_by_p.at(planned->second);
        runtime.gpu_evaluator->relinearize(source,runtime.gpu_relin_keys,destination);
    }
    void relinearize_rescale_x1(const CT &source,CT &destination,bool double_moddown) {
        if(!prepared)throw std::logic_error("application KeySwitch keys are not prepared");
        auto planned=relin_q_to_p.find(source.meta.q_count);
        if(planned==relin_q_to_p.end())
            throw std::logic_error("unplanned application joint x1 relinearization Q level");
        auto &runtime=*relin_by_p.at(planned->second);
        runtime.gpu_evaluator->relinearize_rescale_x1_hybrid(
            source,runtime.gpu_relin_keys,destination,double_moddown);
    }
    void relinearize_rescale_x2(const CT &source,CT &destination) {
        if(!prepared)throw std::logic_error("application KeySwitch keys are not prepared");
        auto planned=relin_q_to_p.find(source.meta.q_count);
        if(planned==relin_q_to_p.end())
            throw std::logic_error("unplanned application joint relinearization Q level");
        auto &runtime=*relin_by_p.at(planned->second);
        runtime.gpu_evaluator->relinearize_rescale_x2_hybrid(source,runtime.gpu_relin_keys,destination);
    }
    bool relinearize_rescale_pair(const CT &source0,const CT &source1,std::uint32_t drop,CT &destination0,CT &destination1) {
        if(!prepared)throw std::logic_error("application KeySwitch keys are not prepared");
        auto planned=relin_q_to_p.find(source0.meta.q_count);
        if(planned==relin_q_to_p.end())
            throw std::logic_error("unplanned application paired joint relinearization Q level");
        auto &runtime=*relin_by_p.at(planned->second);
        return runtime.gpu_evaluator->try_relinearize_rescale_pair(
            source0,source1,runtime.gpu_relin_keys,drop,
            poseidon::gpu::PairRelinPostOp::DoubleModDownOnly,
            nullptr,nullptr,nullptr,destination0,destination1);
    }
};

} // namespace network_probe
#include "manual_schedule.h"
namespace network_probe {

class ContinuousNetwork {
    const BaselineSession &s;
    const ReluFixture &relu;
    const ApplicationNetworkFixture &fixture;
    ContinuousGraphPlans plans;
    ManualSchedule schedule;
    std::unique_ptr<ManualPeer> peer;
    bool profile_layers=false;
    GpuGaloisKeysData no_keys;
    FixedDnum2ApplicationKeys application_keys;
    std::unique_ptr<ContinuousBootstrap> bootstrap;
    std::unique_ptr<Runtime> stem_runtime,add_runtime,head_runtime;
    std::vector<std::unique_ptr<Runtime>> conv_runtimes;
    std::vector<std::unique_ptr<Runtime>> shortcut_runtimes;
    bool relu_ready=false;
    bool conv_plain_batch=true;
    std::uint64_t graph_transfer_bytes=0,graph_transfer_calls=0;
    poseidon::benchmark::s2c_first::CudaGraphReplay cuda_graph;
    // POSEIDON_OPT_BOOT_PROBE: while set, every Boot input of one eager
    // inference is copied here, so the sweep can re-bootstrap the same
    // ciphertexts under each configuration and compare all slots.
    std::vector<CT> *boot_probe_capture=nullptr;

    // The single-GPU sweep or Graph run shares the graph's private pool for
    // every eager execution as well (see execute_graph).
    // One- or two-GPU schedules (the superopt multi-device graph).
    bool graph_session() const {
        const char *graph_setting=std::getenv("POSEIDON_S2C_CUDA_GRAPH");
        const char *sweep_setting=std::getenv("POSEIDON_OPT_SWEEP");
        return (schedule.devices==1 || schedule.devices==2) &&
            ((graph_setting && std::string(graph_setting)=="1") ||
             (sweep_setting && std::string(sweep_setting).find("POSEIDON_S2C_CUDA_GRAPH=1")!=std::string::npos));
    }

    CT run_bootstrap(const CT &input,ActivityTiming *timing) {
        if(boot_probe_capture) {
            CT copy;s.eval.drop_modulus(input,copy,input.meta.parms_id);
            boot_probe_capture->push_back(std::move(copy));
        }
        return bootstrap->run(input,timing);
    }

    void prepare_cuda_graph() {
        gpu_check_cuda(cudaDeviceSynchronize(), "before graph configuration");
        if(peer) {
            gpu_check_cuda(cudaSetDevice(1), "before peer graph configuration");
            gpu_check_cuda(cudaDeviceSynchronize(), "before peer graph sync");
            gpu_check_cuda(cudaSetDevice(0), "restore primary before graph configuration");
        }
        cuda_graph.reset();
        graph_transfer_bytes=0;graph_transfer_calls=0;
        const char *raw=std::getenv("POSEIDON_S2C_CUDA_GRAPH");
        if(!raw || std::string(raw)=="0")return;
        if(std::string(raw)!="1")throw std::invalid_argument("POSEIDON_S2C_CUDA_GRAPH must be 0 or 1");
        if((schedule.devices!=1 && schedule.devices!=2) || profile_layers)
            throw std::invalid_argument("inference CUDA Graph requires 1 or 2 devices and unprofiled path");
        cuda_graph.prepare([&]{
            if(peer){peer->transfer_bytes=0;peer->transfer_calls=0;}
            auto out=execute_graph(false);
            if(peer){graph_transfer_bytes=peer->transfer_bytes;graph_transfer_calls=peer->transfer_calls;}
            return out;
        }, schedule.devices);
    }

    void report_relu_basis_fusion(bool preparation) const {
        const auto &stats=s.replay.get_moddrop_stats();
        const bool enabled=s.replay.basis_fusion_enabled();
        // 285 checks of two-component ciphertexts (2*N*q words each).
        std::size_t per_relu_basis_q=0;
        for(const auto &stage:relu.stages)
            for(const auto &b:stage.basis)
                per_relu_basis_q+=static_cast<std::size_t>(entry_q-b.work);
        const std::size_t basis_residues=std::size_t(19)*per_relu_basis_q*2*65536;
        if(stats.fused_basis_calls!=(enabled?285:0) ||
            stats.fused_basis_constants!=(enabled?190:0) ||
            stats.fused_basis_products!=(enabled?95:0) ||
            stats.exact_basis_checks!=(enabled && preparation?285:0) ||
            stats.exact_basis_residues!=(enabled && preparation?basis_residues:0))
            throw std::runtime_error("continuous ReLU basis fusion inventory changed: residues="+
                std::to_string(stats.exact_basis_residues));
        std::cout<<(preparation?"RELU_BASIS_FUSION_PREPARED":"RELU_BASIS_FUSION")
            <<" enabled="<<(enabled?"true":"false")<<" calls="<<stats.fused_basis_calls
            <<" constants="<<stats.fused_basis_constants<<" products="<<stats.fused_basis_products
            <<" exact_checks="<<stats.exact_basis_checks<<" exact_residues="<<stats.exact_basis_residues
            <<" online_observer=false coefficients_changed=false rescale_changed=false\n";
    }

    void report_conv_plain_batch(bool preparation) const {
        Runtime::PlainBatchStats total;
        const auto add=[&](const auto &runtime) {
            const auto &stats=runtime->plain_batch_stats;
            total.chains+=stats.chains;total.terms+=stats.terms;total.calls+=stats.calls;
            total.exact_checks+=stats.exact_checks;total.exact_residues+=stats.exact_residues;
            total.pending_terms+=stats.pending_terms;
        };
        for(const auto &runtime:conv_runtimes)add(runtime);
        if(peer)for(const auto &runtime:peer->convs)if(runtime)add(runtime);
        const bool any_conv_split = std::any_of(
            schedule.cuts.begin(), schedule.cuts.end(), [](auto c) { return c != 0; });
        const std::size_t expected_chains = conv_plain_batch ? (conv_merged_masks ? 238 : 160) : 0;
        const std::size_t expected_terms = conv_plain_batch ? (conv_merged_masks ? 2112 : 1440) : 0;
        const std::size_t expected_calls = conv_plain_batch ? (conv_merged_masks ? 244 : 160) : 0;
        const std::size_t conv_residues =
            (any_conv_split ? total.calls : expected_calls) * 2 * 65536 * conv_input_q();
        const bool chains_ok = any_conv_split
            ? (conv_plain_batch ? (total.chains >= expected_chains && total.calls >= total.chains)
                                : (total.chains == 0 && total.calls == 0))
            : (total.chains == expected_chains && total.calls == expected_calls);
        if(!chains_ok ||
            total.terms!=expected_terms || total.pending_terms ||
            total.exact_checks!=(conv_plain_batch && preparation?(any_conv_split?total.calls:expected_calls):0) ||
            total.exact_residues!=(conv_plain_batch && preparation?conv_residues:0))
            throw std::runtime_error("continuous Conv plain batch inventory changed: chains="+
                std::to_string(total.chains)+" calls="+std::to_string(total.calls)+
                " residues="+std::to_string(total.exact_residues));
        std::cout<<(preparation?"CONV_PLAIN_BATCH_PREPARED":"CONV_PLAIN_BATCH")
            <<" enabled="<<(conv_plain_batch?"true":"false")
            <<" chains="<<total.chains<<" terms="<<total.terms<<" calls="<<total.calls
            <<" exact_checks="<<total.exact_checks<<" exact_residues="<<total.exact_residues
            <<" pending="<<total.pending_terms
            <<" online_observer=false coefficients_changed=false rescale_changed=false\n";
    }

    CT execute_relu(const CT &input,bool capture,ActivityTiming *timing) {
        s.replay.release_scratch();
        if(capture)s.replay.begin_plaintext_capture();
        else s.replay.begin_plaintext_replay();
        CT output=run_activity(timing,"relu",[&]{
            return evaluate_relu_no_observer(s.replay,relu,input);
        });
        if(capture)s.replay.finish_plaintext_capture();
        else s.replay.finish_plaintext_replay();
        s.replay.release_scratch();
        return output;
    }

    CT execute_conv(std::size_t index,CT input,const ApplicationLayerFixture &layer,
        int h,int w,int c,int k,bool capture,ActivityTiming *timing) {
        struct Restore {~Restore(){cudaSetDevice(0);}} restore;
        if(profile_layers)gpu_check_cuda(cudaDeviceSynchronize(),"layer profile start");
        const auto start=std::chrono::steady_clock::now();
        auto &runtime=*conv_runtimes.at(index);
        if(capture)runtime.begin_prepared_capture();else runtime.begin_prepared_replay();
        auto output=run_activity(timing,"conv_bn",[&]{
            if(!schedule.cuts[index])
                return apply_conv(runtime,tensor_from_device(s.metadata,std::move(input),
                    h,w,c,k,no_keys,s.eval),layer);
            auto &remote=*peer->convs.at(index);
            if(capture)remote.begin_prepared_capture();else remote.begin_prepared_replay();
            Tensor left;
            auto returned=peer->parallel_conv(input,static_cast<std::size_t>(conv_input_q()),
                [&](CT &&uploaded) {
                    auto partial=apply_conv(remote,tensor_from_device(s.metadata,std::move(uploaded),
                        h,w,c,k,no_keys,*peer->eval),layer);
                    if(capture)remote.finish_prepared_capture();else remote.finish_prepared_replay();
                    return std::move(*partial.packs[0].gpu);
                },
                [&]() {
                    left=apply_conv(runtime,tensor_from_device(s.metadata,std::move(input),
                        h,w,c,k,no_keys,s.eval),layer);
                });
            left.packs[0]=runtime.add(left.packs[0],runtime.device(std::move(returned)));
            auto result=app::finish_conv2d_bn_partial(std::move(left),layer.bn_bias,runtime);
            if(result.packs[0].meta.q_count!=6 || std::abs(std::log2(result.packs[0].meta.scale)-40)>1e-7)
                throw std::runtime_error("merged convolution did not produce Q6/scale40");
            return result;
        });
        if(capture)runtime.finish_prepared_capture();else runtime.finish_prepared_replay();
        if(capture && !schedule.cuts[index] && (runtime.rotations!=plans.convolutions.at(index).rotations ||
            runtime.counts!=plans.convolutions.at(index).counts))
            throw std::runtime_error("continuous Conv capture differs from CPU graph");
        if(capture && schedule.cuts[index]) {
            auto rotations=runtime.rotations;
            for(const auto &[q,steps]:peer->convs[index]->rotations)
                rotations[q].insert(steps.begin(),steps.end());
            if(rotations!=plans.convolutions.at(index).rotations)
                throw std::runtime_error("partitioned Conv rotation union differs from CPU graph");
        }
        if(profile_layers) {
            gpu_check_cuda(cudaDeviceSynchronize(),"layer profile completion");
            std::cout<<"MANUAL_LAYER_PROFILE conv="<<index<<" cut="<<schedule.cuts[index]
                <<" groups="<<schedule.groups[index]<<" wall_ms="
                <<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<'\n';
        }
        return std::move(*output.packs[0].gpu);
    }

    CT execute_shortcut(std::size_t block,CT input,int h,int w,int c,int k,
        bool capture,ActivityTiming *timing) {
        auto &runtime=*shortcut_runtimes.at(block);
        if(capture)runtime.begin_prepared_capture();else runtime.begin_prepared_replay();
        auto output=run_activity(timing,"shortcut",[&]{
            return app::downsample_shortcut(tensor_from_device(s.metadata,
                std::move(input),h,w,c,k,no_keys,s.eval),runtime);
        });
        if(capture)runtime.finish_prepared_capture();else runtime.finish_prepared_replay();
        if(capture && (runtime.rotations!=plans.shortcuts.at(block)->rotations ||
            runtime.counts!=plans.shortcuts.at(block)->counts))
            throw std::runtime_error("continuous shortcut capture differs from CPU graph");
        return std::move(*output.packs[0].gpu);
    }

    CT execute_graph(bool capture,ActivityTiming *timing=nullptr) {
        // Start using the graph arena with the first prepared execution, so
        // cached workspaces and graph temporaries reuse the same backing pool.
        // Creating a second arena after warmup duplicates workspace residency.
        gpu::ScopedGpuMemoryResource arena0(graph_session()?cuda_graph.resource(0):nullptr,0);
        gpu::ScopedGpuMemoryResource arena1((graph_session() && schedule.devices==2)?cuda_graph.resource(1):nullptr,1);
        if(capture)stem_runtime->begin_prepared_capture();
        else stem_runtime->begin_prepared_replay();
        auto stem=run_activity(timing,"stem.conv_bn",[&]{
            return app::encrypted_stem_conv2d_bn(fixture.image,32,32,3,16,1,3,3,
                fixture.stem.weights,fixture.stem.bn_scale,fixture.stem.bn_bias,*stem_runtime);
        });
        if(capture)stem_runtime->finish_prepared_capture();
        else stem_runtime->finish_prepared_replay();
        if(stem.packs.size()!=1 ||
            stem.packs[0].meta.q_count!=static_cast<std::size_t>(entry_q) ||
            std::abs(std::log2(stem.packs[0].meta.scale)-40)>1e-7)
            throw std::runtime_error("continuous stem did not produce Q31 (entry_q)/scale40");
        CT stem_q31=std::move(*stem.packs[0].gpu);
        CT active=execute_relu(stem_q31,capture && !relu_ready,timing);
        relu_ready=true;
        int h=32,w=32,c=16,k=1;std::size_t conv_index=0;
        for(std::size_t block_index=0;block_index<fixture.blocks.size();++block_index) {
            const auto &block=fixture.blocks[block_index];
            CT shortcut;run_activity(timing,"residual.clone",[&]{
                s.eval.drop_modulus(active,shortcut,active.meta.parms_id);
            });
            auto first=execute_conv(conv_index++,std::move(active),block.conv1,
                h,w,c,k,capture,timing);
            auto first_active=execute_relu(run_bootstrap(first,timing),false,timing);
            const int next_h=h/block.conv1.stride,next_w=w/block.conv1.stride;
            const int next_k=k*block.conv1.stride;
            auto second=execute_conv(conv_index++,std::move(first_active),block.conv2,
                next_h,next_w,block.conv1.output_channels,next_k,capture,timing);
            if(block.option_a_shortcut)
                shortcut=execute_shortcut(block_index,std::move(shortcut),
                    h,w,c,k,capture,timing);
            auto left=tensor_from_device(s.metadata,std::move(second),next_h,next_w,
                block.conv2.output_channels,next_k,no_keys,s.eval);
            auto right=tensor_from_device(s.metadata,std::move(shortcut),next_h,next_w,
                block.conv2.output_channels,next_k,no_keys,s.eval);
            auto summed=run_activity(timing,"residual.add",[&]{
                return app::residual_add(left,right,*add_runtime);
            });
            active=execute_relu(run_bootstrap(*summed.packs[0].gpu,timing),false,timing);
            h=next_h;w=next_w;c=block.conv2.output_channels;k=next_k;
        }
        if(capture)head_runtime->begin_prepared_capture();
        else head_runtime->begin_prepared_replay();
        auto logits=run_activity(timing,"head",[&]{
            auto tensor=tensor_from_device(s.metadata,std::move(active),h,w,c,k,
                no_keys,s.eval);
            auto features=app::global_average_pool(tensor,40,*head_runtime);
            return app::fully_connected(features,64,fixture.linear_weight,
                fixture.linear_bias,10,*head_runtime);
        });
        if(capture)head_runtime->finish_prepared_capture();
        else head_runtime->finish_prepared_replay();
        if(capture && (head_runtime->rotations!=plans.head.rotations ||
            head_runtime->counts!=plans.head.counts))
            throw std::runtime_error("continuous head capture differs from CPU graph");
        return std::move(*logits.gpu);
    }

public:
    ContinuousNetwork(const BaselineSession &session,const ReluFixture &r,
        const ApplicationNetworkFixture &f)
        :s(session),relu(r),fixture(f),plans(s.metadata,fixture),schedule(f),application_keys(s) {
        const auto steps=plans.steps();
        if(steps.size()!=109)
            throw std::runtime_error("continuous direct rotation union changed");
        application_keys.prepare(plans.rotations,relu);
        bootstrap=std::make_unique<ContinuousBootstrap>(s);
        stem_runtime=std::make_unique<Runtime>(s.metadata,&s.eval,&no_keys,
            [&](const std::vector<double> &slots){return s.encrypt_application_input(slots);});
        add_runtime=std::make_unique<Runtime>(s.metadata,&s.eval,&no_keys);
        auto rotation_resolver=[this](std::size_t q) {
            return application_keys.rotation_backend(q);
        };
        conv_runtimes.reserve(plans.convolutions.size());
        if(const char *raw=std::getenv("POSEIDON_CONV_PLAIN_BATCH")) {
            const std::string value(raw);
            if(value!="0" && value!="1")
                throw std::invalid_argument("POSEIDON_CONV_PLAIN_BATCH must be 0 or 1");
            conv_plain_batch=value=="1";
        }
        for(std::size_t i=0;i<plans.convolutions.size();++i) {
            conv_runtimes.push_back(std::make_unique<Runtime>(
                s.metadata,&s.eval,&no_keys,Runtime::InputEncryptor{},rotation_resolver));
            conv_runtimes.back()->plain_batch_enabled=conv_plain_batch;
            if(schedule.cuts[i]) {
                conv_runtimes.back()->conv_return_partial=true;
                conv_runtimes.back()->conv_group_end=schedule.cuts[i];
            }
        }
        if(schedule.devices==2) {
            const char *cupti=std::getenv("POSEIDON_S2C_CUPTI");
            if(!cupti || std::string(cupti)!="0")
                throw std::invalid_argument("dual-GPU scheduling requires POSEIDON_S2C_CUPTI=0");
            peer=std::make_unique<ManualPeer>(s,schedule,
                plans.rotations.at(static_cast<std::size_t>(conv_input_q())),conv_plain_batch,
                bootstrap->profile_data(),bootstrap->profile_options());
            if(schedule.replicated_prefix)
                bootstrap->set_parallel_prefix([this](const CT &input) {peer->begin_prefix(input);});
            if(schedule.evalmod_parallel)
                bootstrap->set_parallel_evalmod([this](const CT &input,const std::function<void()> &real,CT &output) {
                    peer->parallel_evalmod(input,real,output);
                });
            if(!schedule.linear_levels.empty())
                bootstrap->set_parallel_linear([this](const CT &input,const GpuMatrixPlainQP &matrix,
                    const std::function<void(const GpuMatrixPlainQP &,CT &)> &primary,CT &output) {
                    return peer->parallel_linear(input,matrix,primary,output,s.eval);
                });
        }
        stem_runtime->plain_batch_enabled=conv_plain_batch;
        shortcut_runtimes.resize(fixture.blocks.size());
        for(std::size_t i=0;i<fixture.blocks.size();++i)if(plans.shortcuts[i]) {
            shortcut_runtimes[i]=std::make_unique<Runtime>(
                s.metadata,&s.eval,&no_keys,Runtime::InputEncryptor{},rotation_resolver);
            shortcut_runtimes[i]->plain_batch_enabled=conv_plain_batch;
        }
        head_runtime=std::make_unique<Runtime>(
            s.metadata,&s.eval,&no_keys,Runtime::InputEncryptor{},rotation_resolver);
        head_runtime->plain_batch_enabled=conv_plain_batch;
        s.replay.set_relinearize_callback([this](const CT &source,CT &destination) {
            application_keys.relinearize(source,destination);
        },[this](const CT &source,CT &destination) {
            application_keys.relinearize_rescale_x2(source,destination);
        },[this](const CT &source,CT &destination,bool double_moddown) {
            application_keys.relinearize_rescale_x1(source,destination,double_moddown);
        },[this](const CT &source0,const CT &source1,std::uint32_t drop,CT &destination0,CT &destination1) {
            return application_keys.relinearize_rescale_pair(source0,source1,drop,destination0,destination1);
        });
        std::cout<<"CONTINUOUS_PREPARE_DIRECT rotations="<<steps.size()
            <<" levels="<<plans.levels().size()
            <<" hoisted=true level_aware_p=true\n";
    }

    ~ContinuousNetwork() {s.replay.clear_relinearize_callback();}

    int run_clean_samples() {
        const auto option=[](const char *name,int fallback,int low) {
            const char *raw=std::getenv(name);
            if(!raw || !*raw)return fallback;
            char *end=nullptr;const long value=std::strtol(raw,&end,10);
            if(end==raw || *end!='\0' || value<low || value>100)
                throw std::invalid_argument(std::string(name)+" is outside the sampling range");
            return static_cast<int>(value);
        };
        const int warmups=option("POSEIDON_S2C_EXTRA_WARMUPS",0,0);
        const int iterations=option("POSEIDON_S2C_ITERATIONS",1,1);
        prepare_cuda_graph();
        for(int i=0;i<warmups;++i) {
            CT warm;
            if(cuda_graph.ready())cuda_graph.launch();else warm=execute_graph(false);
            gpu_check_cuda(cudaDeviceSynchronize(),"extra warmup completion");
        }
        cudaEvent_t start=nullptr,stop=nullptr;
        gpu_check_cuda(cudaEventCreate(&start),"clean start event");
        gpu_check_cuda(cudaEventCreate(&stop),"clean stop event");
        struct Cleanup {cudaEvent_t a,b;~Cleanup(){cudaEventDestroy(a);cudaEventDestroy(b);}} cleanup{start,stop};
        for(int iteration=0;iteration<iterations;++iteration) {
            gpu_check_cuda(cudaDeviceSynchronize(),"clean timing start");
            s.replay.reset_moddrop_stats();
            if(peer){peer->transfer_bytes=0;peer->transfer_calls=0;}
            gpu_check_cuda(cudaEventRecord(start,poseidon::gpu::gpu_execution_stream()),"clean start");
            nvtxRangePushA("s2c.online");
            const auto begin=std::chrono::steady_clock::now();
            CT eager_logits;
            const CT &logits=cuda_graph.ready()?cuda_graph.launch():(eager_logits=execute_graph(false));
            const auto submitted=std::chrono::steady_clock::now();
            gpu_check_cuda(cudaEventRecord(stop,poseidon::gpu::gpu_execution_stream()),"clean stop");
            gpu_check_cuda(cudaDeviceSynchronize(),"clean inference completion");
            const auto end=std::chrono::steady_clock::now();
            nvtxRangePop();
            float event_ms=0;
            gpu_check_cuda(cudaEventElapsedTime(&event_ms,start,stop),"clean elapsed");
            const auto decoded=s.replay.decoded_after_timing(logits);
            if(decoded.size()<fixture.reference_logits.size())
                throw std::runtime_error("post-timing logits are truncated");
            double error=0;int prediction=0,reference=0;
            for(std::size_t i=0;i<fixture.reference_logits.size();++i) {
                const double difference=std::abs(decoded[i].real()-fixture.reference_logits[i]);
                if(!std::isfinite(difference))throw std::runtime_error("nonfinite output logit");
                error=std::max(error,difference);
                if(decoded[i].real()>decoded[prediction].real())prediction=int(i);
                if(fixture.reference_logits[i]>fixture.reference_logits[reference])reference=int(i);
            }
            const bool passed=error<=0.1 && prediction==reference;
            std::cout << "RETEST_LOGITS iteration=" << iteration+1;
            for (std::size_t i=0;i<fixture.reference_logits.size();++i)
                std::cout << ' ' << decoded[i].real();
            std::cout << "\nRETEST_LOGITS_IMAG iteration=" << iteration+1;
            for (std::size_t i=0;i<fixture.reference_logits.size();++i)
                std::cout << ' ' << decoded[i].imag();
            std::cout << "\nRETEST_REFERENCE_LOGITS iteration=" << iteration+1;
            for (double logit:fixture.reference_logits) std::cout << ' ' << logit;
            std::cout << "\nRETEST_RESULT_METADATA iteration=" << iteration+1
                      << " q=" << logits.meta.q_count
                      << " log_scale=" << std::log2(logits.meta.scale)
                      << " reference_prediction=" << reference
                      << " true_label=" << fixture.true_label << '\n';
            std::cout<<"CONTINUOUS_TIMING_RESULT mode=clean_wall_no_cupti"
                <<" cuda_graph="<<(cuda_graph.ready()?"true":"false")
                <<" schedule="<<schedule.id<<" devices="<<schedule.devices
                <<" evalmod_parallel="<<(schedule.evalmod_parallel?"true":"false")
                <<" async_transfers="<<(schedule.async_transfers?"true":"false")
                <<" replicated_prefix="<<(schedule.replicated_prefix?"true":"false")
                <<" linear_levels="<<nlohmann::json(schedule.linear_levels).dump()
                <<" transfer_bytes="<<(peer?(cuda_graph.ready()?graph_transfer_bytes:peer->transfer_bytes):0)
                <<" transfer_calls="<<(peer?(cuda_graph.ready()?graph_transfer_calls:peer->transfer_calls):0)
                <<" iteration="<<iteration+1<<" iterations="<<iterations
                <<" wall_ms="<<std::chrono::duration<double,std::milli>(end-begin).count()
                <<" cuda_event_ms="<<event_ms
                <<" host_enqueue_ms="<<std::chrono::duration<double,std::milli>(submitted-begin).count()
                <<" prediction="<<prediction<<" accuracy="<<(passed?"PASS":"FAIL")
                <<" max_logit_error="<<error
                <<" bootstrap_implementation="<<bootstrap->implementation()
                <<resnet20_levels_summary()<<std::endl;
            if(!passed)return 1;
        }
        const char *profile=std::getenv("POSEIDON_S2C_STAGE_PROFILE");
        if(profile && std::string(profile)=="1") {
            cuda_graph.reset();
            profile_layers=true;
            auto profiled=execute_graph(false);
            gpu_check_cuda(cudaDeviceSynchronize(),"layer profiling completion");
            profile_layers=false;
        }
        return 0;
    }

    int run() {
        s.replay.reset_moddrop_stats();
        s.replay.set_basis_preparation_checks(true);
        auto warm=execute_graph(true);
        s.replay.set_basis_preparation_checks(false);
        gpu_check_cuda(cudaDeviceSynchronize(),"continuous prepared warmup");
        warm=CT{};gpu_check_cuda(cudaDeviceSynchronize(),"continuous release warmup output");
        report_conv_plain_batch(true);
        report_relu_basis_fusion(true);
        if(stem_runtime->prepared_input_count()!=27 ||
            stem_runtime->prepared_plaintext_count()!=28 ||
            s.replay.plaintext_cache_size()!=46)
            throw std::runtime_error("continuous resident cache contract mismatch");
        std::size_t conv_plaintexts=0,shortcut_plaintexts=0;
        for(const auto &runtime:conv_runtimes)conv_plaintexts+=runtime->prepared_plaintext_count();
        if(peer)for(const auto &runtime:peer->convs)if(runtime)conv_plaintexts+=runtime->prepared_plaintext_count();
        for(const auto &runtime:shortcut_runtimes)if(runtime)
            shortcut_plaintexts+=runtime->prepared_plaintext_count();
        // 1440 kernel taps and 18 biases, plus the placement masks: 160 support
        // masks and 78 selectors, or 672 merged masks (one per output channel).
        const std::size_t expected_conv_plaintexts=1440+18+(conv_merged_masks?672:160+78);
        if(conv_plaintexts!=expected_conv_plaintexts || shortcut_plaintexts!=48 ||
            head_runtime->prepared_plaintext_count()!=93)
            throw std::runtime_error("continuous public plaintext inventory changed: conv="+
                std::to_string(conv_plaintexts)+" shortcut="+std::to_string(shortcut_plaintexts)+
                " head="+std::to_string(head_runtime->prepared_plaintext_count()));
        std::size_t free_bytes=0,total_bytes=0;
        gpu_check_cuda(cudaMemGetInfo(&free_bytes,&total_bytes),"continuous prepared memory");
        const auto c2s_tile_batches=bootstrap->c2s_tile_batches();
        const char *tile_override=std::getenv("POSEIDON_GPU_DOUBLE_HOIST_BABY_TILE");
        if((tile_override==nullptr || *tile_override=='\0') &&
            (bootstrap->c2s_baby_tile_size()!=8 ||
             bootstrap->c2s_matrix_count()!=3 ||
             c2s_tile_batches!=3))
            throw std::runtime_error(
                "continuous default C2S full-baby tile contract changed");
        std::cout<<"CONTINUOUS_PREPARED inputs=27 stem_plaintexts=28"
            <<" conv_plaintexts="<<conv_plaintexts
            <<" shortcut_plaintexts="<<shortcut_plaintexts
            <<" relu_plaintexts="<<s.replay.plaintext_cache_size()
            <<" head_plaintexts="<<head_runtime->prepared_plaintext_count()
            <<" bootstrap_s2c_baby_tile="<<bootstrap->stc_baby_tile_size()
            <<" bootstrap_c2s_baby_tile="<<bootstrap->c2s_baby_tile_size()
            <<" bootstrap_c2s_tile_batches="<<c2s_tile_batches
            <<" free_MiB="<<double(free_bytes)/(1ULL<<20)<<'\n';

        // POSEIDON_S2C_CUPTI=0 times the inference without the CUPTI collector
        // (no per-API activity records), the condition Cerium's program.run()
        // is timed under. Only wall, event and enqueue time and the accuracy
        // check are reported then; the category breakdown needs CUPTI.
        const char *cupti_raw=std::getenv("POSEIDON_S2C_CUPTI");
        const bool cupti=!(cupti_raw && std::string(cupti_raw)=="0");
        // POSEIDON_OPT_SWEEP (A800 catch-up, 2026-11-13): time several switch
        // settings after this one setup. Format "label[:VAR=V[,VAR=V]][;...]".
        // Per configuration: one untimed inference (accuracy check), then two
        // timed ones; if they differ by more than 10%, a third, and the
        // median is reported, otherwise the smaller of the two.
        if(const char *sweep_raw=std::getenv("POSEIDON_OPT_SWEEP");!cupti && sweep_raw && *sweep_raw) {
            struct SweepConfig{std::string label;std::vector<std::pair<std::string,std::string>> vars;};
            std::vector<SweepConfig> configs;std::set<std::string> touched;
            std::stringstream list(sweep_raw);std::string item;
            while(std::getline(list,item,';')) {
                if(item.empty())continue;
                SweepConfig config;const auto colon=item.find(':');
                config.label=item.substr(0,colon);
                if(colon!=std::string::npos) {
                    std::stringstream assignments(item.substr(colon+1));std::string assignment;
                    while(std::getline(assignments,assignment,',')) {
                        const auto eq=assignment.find('=');
                        if(eq==std::string::npos||eq==0)
                            throw std::invalid_argument("POSEIDON_OPT_SWEEP: bad assignment "+assignment);
                        config.vars.emplace_back(assignment.substr(0,eq),assignment.substr(eq+1));
                        touched.insert(assignment.substr(0,eq));
                    }
                }
                configs.push_back(std::move(config));
            }
            std::map<std::string,std::optional<std::string>> original;
            for(const auto &name:touched) {
                const char *v=std::getenv(name.c_str());
                original[name]=v?std::optional<std::string>(v):std::nullopt;
            }
            auto restore=[&] {
                for(const auto &[name,value]:original) {
                    if(value)setenv(name.c_str(),value->c_str(),1);else unsetenv(name.c_str());
                }
            };
            cudaEvent_t sweep_start=nullptr,sweep_stop=nullptr;
            gpu_check_cuda(cudaEventCreate(&sweep_start),"sweep start event");
            gpu_check_cuda(cudaEventCreate(&sweep_stop),"sweep stop event");
            struct SweepEvents {cudaEvent_t &a,&b;~SweepEvents(){if(a)cudaEventDestroy(a);if(b)cudaEventDestroy(b);}} sweep_events{sweep_start,sweep_stop};
            struct Sample{double wall_ms,event_ms,enqueue_ms,max_error;int prediction;bool pass;std::uint64_t digest;};
            auto infer=[&]()->Sample {
                gpu_check_cuda(cudaDeviceSynchronize(),"sweep start sync");
                gpu_check_cuda(cudaEventRecord(sweep_start),"sweep record start");
                const auto begin=std::chrono::steady_clock::now();
                CT eager_out;
                const CT &out=cuda_graph.ready()?cuda_graph.launch():(eager_out=execute_graph(false));
                const auto enqueued=std::chrono::steady_clock::now();
                gpu_check_cuda(cudaEventRecord(sweep_stop),"sweep record stop");
                gpu_check_cuda(cudaDeviceSynchronize(),"sweep completion");
                const auto end=std::chrono::steady_clock::now();
                float event_ms=0;gpu_check_cuda(cudaEventElapsedTime(&event_ms,sweep_start,sweep_stop),"sweep event");
                const auto decoded=s.replay.decoded_after_timing(out);
                if(decoded.size()<fixture.reference_logits.size())
                    throw std::runtime_error("sweep logits are truncated");
                double max_error=0;int gpu_prediction=0,plain_prediction=0;
                for(std::size_t index=0;index<fixture.reference_logits.size();++index) {
                    max_error=std::max(max_error,std::abs(decoded[index].real()-fixture.reference_logits[index]));
                    if(decoded[index].real()>decoded[gpu_prediction].real())gpu_prediction=int(index);
                    if(fixture.reference_logits[index]>fixture.reference_logits[plain_prediction])plain_prediction=int(index);
                }
                const bool pass=std::isfinite(max_error) && max_error<=0.1 && gpu_prediction==plain_prediction;
                // FNV-1a over the decoded logits: equal digests = bit-identical output.
                std::uint64_t digest=1469598103934665603ULL;
                for(std::size_t index=0;index<fixture.reference_logits.size();++index) {
                    const double parts[2]={decoded[index].real(),decoded[index].imag()};
                    const auto *bytes=reinterpret_cast<const unsigned char *>(parts);
                    for(std::size_t k=0;k<sizeof(parts);++k){digest^=bytes[k];digest*=1099511628211ULL;}
                }
                return {std::chrono::duration<double,std::milli>(end-begin).count(),double(event_ms),
                    std::chrono::duration<double,std::milli>(enqueued-begin).count(),max_error,gpu_prediction,pass,digest};
            };
            // POSEIDON_OPT_BOOT_PROBE=1: copy the 18 Boot inputs of one eager
            // inference, then, per configuration and before its Graph is
            // captured, bootstrap each copy again and compare every slot with
            // the decoded input (Boot is the identity on the real part) and
            // with the first configuration's output.
            const char *probe_raw=std::getenv("POSEIDON_OPT_BOOT_PROBE");
            const bool boot_probe=probe_raw && std::string(probe_raw)=="1";
            std::vector<CT> probe_inputs;
            std::vector<std::vector<std::complex<double>>> probe_expected,probe_first;
            if(boot_probe) {
                std::vector<CT> captured;boot_probe_capture=&captured;
                {CT ignored=execute_graph(false);}
                boot_probe_capture=nullptr;
                gpu_check_cuda(cudaDeviceSynchronize(),"boot probe capture");
                // Copy out of the graph pool before any later reconfiguration.
                for(const auto &c:captured) {
                    CT copy;s.eval.drop_modulus(c,copy,c.meta.parms_id);
                    probe_inputs.push_back(std::move(copy));
                }
                captured.clear();
                gpu_check_cuda(cudaDeviceSynchronize(),"boot probe copy");
                for(const auto &c:probe_inputs)probe_expected.push_back(s.replay.decoded_after_timing(c));
                std::cout<<"OPT_BOOT_PROBE_INPUTS count="<<probe_inputs.size()<<'\n';
            }
            auto run_boot_probe=[&](const std::string &label) {
                gpu::ScopedGpuMemoryResource arena(graph_session()?cuda_graph.resource():nullptr);
                double worst=0,worst_imag=0,worst_diff=0;long double squares=0;std::size_t count=0;
                const bool first_config=probe_first.empty();
                for(std::size_t i=0;i<probe_inputs.size();++i) {
                    CT refreshed=bootstrap->run(probe_inputs[i],nullptr);
                    gpu_check_cuda(cudaDeviceSynchronize(),"boot probe run");
                    auto got=s.replay.decoded_after_timing(refreshed);
                    const auto &want=probe_expected[i];
                    if(got.size()!=want.size())throw std::runtime_error("boot probe slot count changed");
                    double boot_max=0,boot_diff=0;
                    for(std::size_t j=0;j<got.size();++j) {
                        const double e=std::abs(got[j].real()-want[j].real());
                        boot_max=std::max(boot_max,e);squares+=static_cast<long double>(e)*e;++count;
                        worst_imag=std::max(worst_imag,std::abs(got[j].imag()));
                        if(!first_config)boot_diff=std::max(boot_diff,std::abs(got[j]-probe_first[i][j]));
                    }
                    if(first_config)probe_first.push_back(std::move(got));
                    worst=std::max(worst,boot_max);worst_diff=std::max(worst_diff,boot_diff);
                    std::cout<<"OPT_BOOT_PROBE config="<<label<<" boot="<<i<<" max_err="<<boot_max
                        <<" max_diff_vs_first="<<boot_diff<<'\n';
                }
                std::cout<<"OPT_BOOT_PROBE_SUMMARY config="<<label<<" boots="<<probe_inputs.size()
                    <<" slots="<<count<<" max_err="<<worst
                    <<" rms_err="<<(count?double(std::sqrt(squares/count)):0.0)
                    <<" max_imag="<<worst_imag<<" max_diff_vs_first="<<worst_diff<<'\n'<<std::flush;
            };
            bool all_pass=true;
            for(const auto &config:configs) {
                restore();
                for(const auto &[name,value]:config.vars)setenv(name.c_str(),value.c_str(),1);
                poseidon::gpu::reload_opt_flags();
                if(boot_probe) {
                    gpu_check_cuda(cudaDeviceSynchronize(),"before boot probe");
                    cuda_graph.reset();
                    run_boot_probe(config.label);
                }
                prepare_cuda_graph();
                std::string settings;
                for(const auto &[name,value]:config.vars)settings+=(settings.empty()?"":",")+name+"="+value;
                const auto warm_sample=infer();
                std::cout<<"OPT_WARM config="<<config.label<<" wall_ms="<<warm_sample.wall_ms
                    <<" accuracy="<<(warm_sample.pass?"PASS":"FAIL")<<" max_logit_error="
                    <<std::setprecision(17)<<warm_sample.max_error<<std::setprecision(6)
                    <<" digest="<<std::hex<<warm_sample.digest<<std::dec<<'\n';
                std::vector<Sample> timed{infer(),infer()};
                auto spread=[&]{
                    const auto [lo,hi]=std::minmax_element(timed.begin(),timed.end(),
                        [](const Sample &a,const Sample &b){return a.wall_ms<b.wall_ms;});
                    return (hi->wall_ms-lo->wall_ms)/lo->wall_ms;
                };
                const double first_spread=spread();
                if(first_spread>0.10)timed.push_back(infer());
                std::vector<double> walls;for(const auto &t:timed)walls.push_back(t.wall_ms);
                std::sort(walls.begin(),walls.end());
                const double chosen=walls.size()==2?walls[0]:walls[1];
                bool pass=warm_sample.pass;double max_error=warm_sample.max_error;
                std::string sample_text;
                for(std::size_t i=0;i<timed.size();++i) {
                    pass=pass&&timed[i].pass;max_error=std::max(max_error,timed[i].max_error);
                    std::ostringstream one;one<<timed[i].wall_ms;
                    sample_text+=(i?"/":"")+one.str();
                    std::cout<<"OPT_SAMPLE config="<<config.label<<" run="<<i+1<<" wall_ms="<<timed[i].wall_ms
                        <<" cuda_graph="<<(cuda_graph.ready()?"true":"false")
                        <<" cuda_event_ms="<<timed[i].event_ms<<" host_enqueue_ms="<<timed[i].enqueue_ms
                        <<" prediction="<<timed[i].prediction<<" accuracy="<<(timed[i].pass?"PASS":"FAIL")
                        <<" max_logit_error="<<std::setprecision(17)<<timed[i].max_error<<std::setprecision(6)
                        <<" digest="<<std::hex<<timed[i].digest<<std::dec<<'\n';
                }
                all_pass=all_pass&&pass;
                std::cout<<"OPT_CONFIG_RESULT config="<<config.label<<" chosen_ms="<<chosen
                    <<" rule="<<(walls.size()==2?"min_of_2":"median_of_3")<<" spread2="<<first_spread
                    <<" samples_ms="<<sample_text<<" accuracy="<<(pass?"PASS":"FAIL")
                    <<" max_logit_error="<<std::setprecision(17)<<max_error<<std::setprecision(6)
                    <<" digest="<<std::hex<<warm_sample.digest<<std::dec
                    <<" digest_stable="<<(std::all_of(timed.begin(),timed.end(),[&](const Sample &t){return t.digest==warm_sample.digest;})?"true":"false")
                    <<" settings="<<(settings.empty()?"default":settings)
                    <<" bootstrap_implementation="<<bootstrap->implementation()<<'\n'<<std::flush;
            }
            cuda_graph.reset();restore();poseidon::gpu::reload_opt_flags();
            std::cout<<"OPT_SWEEP_DONE configs="<<configs.size()<<" accuracy="<<(all_pass?"PASS":"FAIL")<<'\n';
            return all_pass?0:1;
        }
        if(!cupti)return run_clean_samples();
        if(const char *graph=std::getenv("POSEIDON_S2C_CUDA_GRAPH");graph && std::string(graph)!="0")
            throw std::invalid_argument("CUDA Graph timing requires POSEIDON_S2C_CUPTI=0");
        poseidon::benchmark::s2c_first::GpuActivityTiming activity;
        cudaEvent_t start_event=nullptr,stop_event=nullptr;
        gpu_check_cuda(cudaEventCreate(&start_event),"continuous start event");
        gpu_check_cuda(cudaEventCreate(&stop_event),"continuous stop event");
        struct EventCleanup {cudaEvent_t &a,&b;~EventCleanup(){
            if(a)cudaEventDestroy(a);if(b)cudaEventDestroy(b);}} cleanup{start_event,stop_event};
        gpu_check_cuda(cudaDeviceSynchronize(),"continuous timing start sync");
        s.replay.reset_moddrop_stats();
        activity.begin_continuous();
        gpu_check_cuda(cudaEventRecord(start_event),"continuous record start");
        nvtxRangePushA("s2c.online");
        const auto wall_begin=std::chrono::steady_clock::now();
        auto logits=execute_graph(false,&activity);
        const auto enqueue_end=std::chrono::steady_clock::now();
        gpu_check_cuda(cudaEventRecord(stop_event),"continuous record stop");
        gpu_check_cuda(cudaDeviceSynchronize(),"continuous inference completion");
        const auto wall_end=std::chrono::steady_clock::now();
        nvtxRangePop();
        float event_ms=0;gpu_check_cuda(cudaEventElapsedTime(
            &event_ms,start_event,stop_event),"continuous event elapsed");
        auto result=activity.finish();result.print();
        report_conv_plain_batch(false);
        report_relu_basis_fusion(false);
        const auto &moddrop_stats=s.replay.get_moddrop_stats();
        const bool leaf_fusion=s.replay.leaf_fusion_enabled();
        const bool basis_fusion=s.replay.basis_fusion_enabled();
        if(moddrop_stats.fused_leaf_calls!=(leaf_fusion?266:0) ||
            moddrop_stats.fused_leaf_terms!=(leaf_fusion?570:0) ||
            moddrop_stats.fused_leaf_adds_removed!=(leaf_fusion?304:0) ||
            moddrop_stats.exact_leaf_checks!=0 || moddrop_stats.exact_leaf_residues!=0)
            throw std::runtime_error("continuous ReLU fused leaf inventory changed");
        if(relu_q_consumed==22) {
            if(s.replay.zero_copy_moddrop_enabled() && moddrop_stats.inplace_calls!=494)
                throw std::runtime_error("continuous ReLU zero-copy ModDrop inventory changed");
            if(s.replay.q_prefix_views_enabled() &&
                (moddrop_stats.prefix_multiply_calls!=513 ||
                 moddrop_stats.prefix_multiply_plain_calls!=
                    (leaf_fusion?95:665)-(basis_fusion?95:0) ||
                 moddrop_stats.prefix_source_views!=1463 ||
                 moddrop_stats.prefix_discarded_q_limbs!=1159))
                throw std::runtime_error("continuous ReLU Q-prefix view inventory changed");
            if(s.replay.zero_copy_moddrop_enabled() &&
                s.replay.q_prefix_views_enabled() &&
                moddrop_stats.materialized_calls!=19)
                throw std::runtime_error("continuous ReLU materialized ModDrop inventory changed");
        }
        std::cout<<"RELU_MODDROP zero_copy="
            <<(s.replay.zero_copy_moddrop_enabled()?"true":"false")
            <<" q_prefix_views="
            <<(s.replay.q_prefix_views_enabled()?"true":"false")
            <<" materialized_calls="<<moddrop_stats.materialized_calls
            <<" inplace_calls="<<moddrop_stats.inplace_calls
            <<" inplace_discarded_q_limbs="
            <<moddrop_stats.inplace_discarded_q_limbs
            <<" prefix_multiply_calls="<<moddrop_stats.prefix_multiply_calls
            <<" prefix_multiply_plain_calls="
            <<moddrop_stats.prefix_multiply_plain_calls
            <<" prefix_source_views="<<moddrop_stats.prefix_source_views
            <<" prefix_discarded_q_limbs="
            <<moddrop_stats.prefix_discarded_q_limbs<<'\n';
        std::cout<<"RELU_LEAF_FUSION enabled="<<(leaf_fusion?"true":"false")
            <<" calls="<<moddrop_stats.fused_leaf_calls
            <<" terms="<<moddrop_stats.fused_leaf_terms
            <<" adds_removed="<<moddrop_stats.fused_leaf_adds_removed
            <<" exact_checks="<<moddrop_stats.exact_leaf_checks
            <<" online_observer=false coefficients_changed=false rescale_changed=false\n";
        // The library Boot is one call per bootstrap; its stages are NVTX
        // ranges inside GpuEvaluator::bootstrap, not separate categories here.
        const std::vector<std::string> bootstrap_categories=bootstrap->library_boot()
            ? std::vector<std::string>{"bootstrap.library"}
            : std::vector<std::string>{"bootstrap.C2S","bootstrap.EvalMod",
                "bootstrap.ModRaise","bootstrap.S2C","bootstrap.prepare",
                "bootstrap.recombine"};
        std::map<std::string,int> category_calls{
            {"conv_bn",18},{"head",1},{"relu",19},
            {"residual.add",9},{"residual.clone",9},{"shortcut",2},
            {"stem.conv_bn",1}};
        for(const auto &category:bootstrap_categories)
            category_calls.emplace(category,category=="bootstrap.EvalMod"?36:18);
        double breakdown_sum_ms=0;
        for(const auto &[category,stage]:result.stages) {
            if(!category_calls.count(category))
                throw std::runtime_error("unexpected continuous timing category: "+category);
            breakdown_sum_ms+=stage.gpu_ms;
            std::cout<<"GPU_ACTIVITY_BREAKDOWN category="<<category
                <<" gpu_ms="<<stage.gpu_ms
                <<" calls="<<category_calls.at(category)<<'\n';
        }
        if(result.stages.size()!=category_calls.size())
            throw std::runtime_error("continuous timing category inventory changed");
        std::cout<<"GPU_ACTIVITY_BREAKDOWN_SUM gpu_ms="<<breakdown_sum_ms
            <<" category_count="<<result.stages.size()<<'\n';
        const auto stage_ms=[&](const char *category) {
            return result.stages.at(category).gpu_ms;
        };
        double bootstrap_ms=0;
        for(const auto &category:bootstrap_categories)
            bootstrap_ms+=stage_ms(category.c_str());
        const std::vector<std::pair<std::string,double>> report_categories{
            {"Conv+BN",stage_ms("conv_bn")+stage_ms("stem.conv_bn")},
            {"ReLU",stage_ms("relu")},
            {"Bootstrap",bootstrap_ms},
            {"Shortcut",stage_ms("shortcut")},
            {"Pool+FC",stage_ms("head")},
            {"Residual/copy",stage_ms("residual.add")+stage_ms("residual.clone")}};
        double report_category_sum_ms=0;
        for(const auto &[category,gpu_ms]:report_categories) {
            report_category_sum_ms+=gpu_ms;
            std::cout<<"GPU_ACTIVITY_CATEGORY category="<<category
                <<" gpu_ms="<<gpu_ms<<'\n';
        }
        std::cout<<"GPU_ACTIVITY_CATEGORY_SUM gpu_ms="<<report_category_sum_ms
            <<" category_count="<<report_categories.size()<<'\n';
        const double enqueue_ms=std::chrono::duration<double,std::milli>(
            enqueue_end-wall_begin).count();
        const double wall_ms=std::chrono::duration<double,std::milli>(
            wall_end-wall_begin).count();
        // Accuracy observation is deliberately after activity.finish(), the
        // stop event and wall_end. Its D2H/decrypt work is not part of online
        // latency or CUPTI's zero-transfer interval.
        const auto decoded=s.replay.decoded_after_timing(logits);
        if(decoded.size()<fixture.reference_logits.size())
            throw std::runtime_error("post-timing logits are truncated");
        std::vector<double> gpu_logits(fixture.reference_logits.size());
        double max_logit_error=0,max_logit_imag=0;
        for(std::size_t index=0;index<gpu_logits.size();++index) {
            gpu_logits[index]=decoded[index].real();
            max_logit_error=std::max(max_logit_error,
                std::abs(gpu_logits[index]-fixture.reference_logits[index]));
            max_logit_imag=std::max(max_logit_imag,std::abs(decoded[index].imag()));
        }
        const auto argmax=[](const std::vector<double> &values) {
            return int(std::distance(values.begin(),
                std::max_element(values.begin(),values.end())));
        };
        const int gpu_prediction=argmax(gpu_logits);
        const int plain_prediction=argmax(fixture.reference_logits);
        const bool accuracy_pass=std::isfinite(max_logit_error) &&
            max_logit_error<=0.1 && gpu_prediction==plain_prediction;
        std::cout<<"POST_TIMING_LOGITS";
        for(double value:gpu_logits)std::cout<<' '<<value;
        std::cout<<'\n';
        std::cout<<"POST_TIMING_REFERENCE_LOGITS";
        for(double value:fixture.reference_logits)std::cout<<' '<<value;
        std::cout<<'\n';
        std::cout<<"POST_TIMING_ACCURACY result="<<(accuracy_pass?"PASS":"FAIL")
            <<" max_logit_error="<<max_logit_error
            <<" max_logit_imag="<<max_logit_imag
            <<" true_label="<<fixture.true_label
            <<" plain_prediction="<<plain_prediction
            <<" gpu_prediction="<<gpu_prediction<<'\n';
        std::cout<<"CONTINUOUS_TIMING_RESULT mode=single_resident_online_inference"
            <<" wall_ms="<<wall_ms<<" cuda_event_ms="<<event_ms
            <<" gpu_activity_union_ms="<<result.gpu_total_ms
            <<" host_enqueue_ms="<<enqueue_ms
            <<" activities="<<result.activities
            <<" host_transfers="<<result.host_transfers
            <<" blocks=9 bootstraps=18 dnum="
            <<(application_dnum1_enabled()?"1_upto_q25_else_2":"2")
            <<resnet20_levels_summary()
            <<" application_keyswitch="
            <<(application_dnum1_enabled()?"level_dnum1":"fixed_dnum2")
            <<" hoisted_rotation=true"
            <<" input_upload_included=false public_material_upload_included=false"
            <<" per_stage_sync=false observer_decryptions=0"
            <<" post_timing_decryptions=1 accuracy="<<(accuracy_pass?"PASS":"FAIL")
            <<" max_logit_error="<<max_logit_error
            <<" intermediate_reencryptions=0 swaps=false"
            <<" compressed_qp_plaintexts=true"
            <<" bootstrap_c2s_baby_tile="<<bootstrap->c2s_baby_tile_size()
            <<" relu_zero_copy_moddrop="
            <<(s.replay.zero_copy_moddrop_enabled()?"true":"false")
            <<" relu_q_prefix_views="
            <<(s.replay.q_prefix_views_enabled()?"true":"false")
            <<" relu_leaf_fusion="<<(s.replay.leaf_fusion_enabled()?"true":"false")
            <<" conv_plain_batch="<<(conv_plain_batch?"true":"false")
            <<" relu_basis_fusion="<<(basis_fusion?"true":"false")
            <<" encrypted_logits_q="<<logits.meta.q_count
            <<" bootstrap_implementation="<<bootstrap->implementation()
            <<" security_approved=false\n";
        return accuracy_pass?0:1;
    }
};
#endif

class Network {
    const BaselineSession &s;
    const ReluFixture &relu;
    const ApplicationNetworkFixture &fixture;
    double maximum_error=0;
    std::string first_failure;
    int bootstraps=0,convolutions=0,residuals=0,input_encryptions=0;
    BootstrapOfflineCache bootstrap_cache;

    CT conv(CT input,const Values &input_reference,const ApplicationLayerFixture &layer,
        int k,const Values &expected,const std::string &label) {
        const auto plan=trace_conv(s.metadata,input_reference,layer,k,expected);
        auto output=run_direct(s,plan,label,[&](const Runtime &runtime) {
            return apply_conv(runtime,tensor_from_device(s.metadata,std::move(input),
                layer.input_h,layer.input_w,layer.input_channels,k,*runtime.keys,s.eval),layer);
        });
        ++convolutions;
        check_boundary(s,label,*output.packs[0].gpu,expected,maximum_error,first_failure);
        return std::move(*output.packs[0].gpu);
    }

public:
    Network(const BaselineSession &session,const ReluFixture &r,
        const ApplicationNetworkFixture &f):s(session),relu(r),fixture(f) {}

    int run(std::size_t max_blocks) {
        if(max_blocks>fixture.blocks.size())throw std::runtime_error("max-blocks exceeds 9");
        std::cout<<"NETWORK_PLAN topology=resnet20 blocks="<<max_blocks
            <<" full_blocks=9 expected_bootstraps="<<2*max_blocks
            <<resnet20_levels_summary()
            <<" encrypted_stem=true intermediate_reencryption=false observer_decryption_only=true\n";

        GpuGaloisKeysData unused;
        Runtime stem_runtime(s.metadata,&s.eval,&unused,[&](const std::vector<double> &slots) {
            ++input_encryptions;return s.encrypt_application_input(slots);
        });
        auto stem=app::encrypted_stem_conv2d_bn(fixture.image,32,32,3,16,1,3,3,
            fixture.stem.weights,fixture.stem.bn_scale,fixture.stem.bn_bias,stem_runtime);
        gpu_check_cuda(cudaDeviceSynchronize(),"finish encrypted ResNet20 stem");
        if(stem.packs.size()!=1 ||
            stem.packs[0].meta.q_count!=static_cast<std::size_t>(entry_q) ||
            std::abs(std::log2(stem.packs[0].meta.scale)-40)>1e-7 || input_encryptions!=27)
            throw std::runtime_error("encrypted stem contract mismatch");
        auto stem_reference=pack_chw(fixture.stem_output,32,32,16,1);
        check_boundary(s,"stem.conv1_bn1",*stem.packs[0].gpu,stem_reference,
            maximum_error,first_failure,2e-4);
        CT stem_q31=std::move(*stem.packs[0].gpu);
        auto active=relu_existing_q31(s,relu,stem_q31,stem_reference,"stem");
        active.reference=pack_chw(fixture.stem_relu_output,32,32,16,1);
        check_boundary(s,"stem.relu",active.ciphertext,active.reference,
            maximum_error,first_failure,2e-3);
        int h=32,w=32,c=16,k=1;

        for(std::size_t index=0;index<max_blocks;++index) {
            const auto &block=fixture.blocks[index];
            const std::string prefix="layer"+std::to_string(block.stage)+"."+std::to_string(block.block);
            CT shortcut;s.eval.drop_modulus(active.ciphertext,shortcut,active.ciphertext.meta.parms_id);
            auto shortcut_reference=active.reference;
            auto first=conv(std::move(active.ciphertext),active.reference,block.conv1,k,
                pack_chw(block.conv1_output,h/block.conv1.stride,w/block.conv1.stride,
                    block.conv1.output_channels,k*block.conv1.stride),prefix+".conv1_bn1");
            ++bootstraps;
            auto first_active=refresh_relu(s,relu,first,
                pack_chw(block.conv1_output,h/block.conv1.stride,w/block.conv1.stride,
                    block.conv1.output_channels,k*block.conv1.stride),prefix+".act1",bootstrap_cache);
            const int next_h=h/block.conv1.stride,next_w=w/block.conv1.stride;
            const int next_k=k*block.conv1.stride;
            auto second=conv(std::move(first_active.ciphertext),first_active.reference,
                block.conv2,next_k,pack_chw(block.conv2_output,next_h,next_w,
                    block.conv2.output_channels,next_k),prefix+".conv2_bn2");

            if(block.option_a_shortcut) {
                const auto expected=pack_chw(block.shortcut_output,next_h,next_w,
                    block.conv2.output_channels,next_k);
                Runtime cpu(s.metadata);auto host=app::downsample_shortcut(
                    tensor_from_host(s.metadata,shortcut_reference,h,w,c,k),cpu);
                if(compare_values("network/shortcut_SIMD_vs_CHW_oracle",*host.packs[0].values,expected)>1e-10)
                    throw std::runtime_error("shortcut oracle mismatch");
                DirectPlan plan{cpu.rotations,cpu.counts};
                auto downsampled=run_direct(s,plan,prefix+".shortcut",[&](const Runtime &runtime) {
                    return app::downsample_shortcut(tensor_from_device(s.metadata,std::move(shortcut),
                        h,w,c,k,*runtime.keys,s.eval),runtime);
                });
                shortcut=std::move(*downsampled.packs[0].gpu);shortcut_reference=expected;
                check_boundary(s,prefix+".shortcut",shortcut,expected,maximum_error,first_failure,2e-2);
            }
            GpuGaloisKeysData add_keys;Runtime add_runtime(s.metadata,&s.eval,&add_keys);
            auto left=tensor_from_device(s.metadata,std::move(second),next_h,next_w,
                block.conv2.output_channels,next_k,add_keys,s.eval);
            auto right=tensor_from_device(s.metadata,std::move(shortcut),next_h,next_w,
                block.conv2.output_channels,next_k,add_keys,s.eval);
            auto sum=app::residual_add(left,right,add_runtime);++residuals;
            const auto residual_reference=pack_chw(block.residual_output,next_h,next_w,
                block.conv2.output_channels,next_k);
            check_boundary(s,prefix+".add",*sum.packs[0].gpu,residual_reference,
                maximum_error,first_failure,2e-2);
            ++bootstraps;
            active=refresh_relu(s,relu,*sum.packs[0].gpu,residual_reference,prefix+".act2",bootstrap_cache);
            active.reference=pack_chw(block.output,next_h,next_w,
                block.conv2.output_channels,next_k);
            check_boundary(s,prefix+".output",active.ciphertext,active.reference,
                maximum_error,first_failure,block.stage==1?2e-2:1.0);
            h=next_h;w=next_w;c=block.conv2.output_channels;k=next_k;
            std::size_t free_bytes=0,total_bytes=0;gpu_check_cuda(cudaMemGetInfo(&free_bytes,&total_bytes),"network memory checkpoint");
            std::cout<<"NETWORK_BLOCK_RESULT block="<<prefix<<" completed="<<index+1
                <<" free_GiB="<<double(free_bytes)/(1ULL<<30)<<" q="<<relu_output_q()<<" log_scale=40\n";
        }

        if(max_blocks<fixture.blocks.size()) {
            const bool pass=first_failure.empty();
            std::cout<<"NETWORK_RESULT integration="<<(pass?"PASS":"FAIL")
                <<" staged=true completed_blocks="<<max_blocks<<" bootstraps="<<bootstraps
                <<" convolutions="<<convolutions<<" residual_adds="<<residuals
                <<" input_encryptions="<<input_encryptions<<" intermediate_reencryptions=0"
                <<" max_boundary_error="<<maximum_error
                <<" first_failure="<<(first_failure.empty()?"none":first_failure)<<'\n';
            return pass?0:1;
        }

        Runtime cpu(s.metadata);auto host_tensor=tensor_from_host(s.metadata,active.reference,h,w,c,k);
        auto host_features=app::global_average_pool(host_tensor,40,cpu);
        auto host_logits=app::fully_connected(host_features,64,fixture.linear_weight,
            fixture.linear_bias,10,cpu);
        Values expected_logits(32768);for(int i=0;i<10;++i)expected_logits[i]=fixture.reference_logits[i];
        if(compare_values("network/head_SIMD_vs_CHW_oracle",*host_logits.values,expected_logits)>1e-10)
            throw std::runtime_error("head oracle mismatch");
        DirectPlan head_plan{cpu.rotations,cpu.counts};
        auto encrypted_logits=run_direct(s,head_plan,"head",[&](const Runtime &runtime) {
            auto tensor=tensor_from_device(s.metadata,std::move(active.ciphertext),h,w,c,k,*runtime.keys,s.eval);
            auto features=app::global_average_pool(tensor,40,runtime);
            return app::fully_connected(features,64,fixture.linear_weight,fixture.linear_bias,10,runtime);
        });
        const auto decoded=decoded_values(s.replay,*encrypted_logits.gpu);
        std::vector<double> logits(10);double logit_error=0;
        for(int i=0;i<10;++i) {
            logits[i]=double(decoded[i].real());
            logit_error=std::max(logit_error,std::abs(logits[i]-fixture.reference_logits[i]));
        }
        const auto argmax=[](const std::vector<double> &v) {
            return int(std::distance(v.begin(),std::max_element(v.begin(),v.end())));
        };
        const int gpu_prediction=argmax(logits),plain_prediction=argmax(fixture.reference_logits);
        const bool pass=first_failure.empty() && std::isfinite(logit_error) &&
            logit_error<=0.1 && gpu_prediction==plain_prediction;
        std::cout<<"NETWORK_LOGITS";for(double value:logits)std::cout<<' '<<value;std::cout<<'\n';
        std::cout<<"NETWORK_REFERENCE_LOGITS";for(double value:fixture.reference_logits)std::cout<<' '<<value;std::cout<<'\n';
        std::cout<<"NETWORK_RESULT integration="<<(pass?"PASS":"FAIL")
            <<" staged=false completed_blocks=9 bootstraps="<<bootstraps
            <<" convolutions="<<convolutions<<" residual_adds="<<residuals
            <<" input_encryptions="<<input_encryptions<<" intermediate_reencryptions=0"
            <<" true_label="<<fixture.true_label<<" plain_prediction="<<plain_prediction
            <<" gpu_prediction="<<gpu_prediction<<" max_logit_error="<<logit_error
            <<" max_boundary_error="<<maximum_error
            <<" first_failure="<<(first_failure.empty()?"none":first_failure)
            <<" full_network_tested=true security_approved=false timing_benchmark=false\n";
        return pass?0:1;
    }
};
} // namespace network_probe

int run_s2c_first_resnet20_application(int argc,char **argv) {
    try {
        const std::string mode=argc>1?argv[1]:"";
        const bool full_inference = mode == "--bounded-inference" || mode == "--unsafe-performance-only";
        bool valid_mode=mode=="--metadata-only" || mode=="--unsafe-accuracy-only";
#ifdef POSEIDON_S2C_FIRST_ENABLE_TIMING
        valid_mode=valid_mode || full_inference;
#endif
        if(argc<4 || argc>6 || !valid_mode)
            throw std::runtime_error("usage: bootstrap_network_precision --bounded-inference|--metadata-only|--unsafe-accuracy-only|--unsafe-performance-only fixture.txt image_id [--max-blocks N]");
#ifndef POSEIDON_S2C_FIRST_ENABLE_TIMING
        if(full_inference)
            throw std::runtime_error("performance mode is available only in the dedicated bench entry");
#endif
        std::size_t parsed=0;const int image=std::stoi(argv[3],&parsed);
        if(parsed!=std::string(argv[3]).size() || image<0 || image>=10000)
            throw std::runtime_error("invalid CIFAR image id");
        std::size_t max_blocks=9;
        if(argc>4) {
            if(std::string(argv[4])!="--max-blocks" || argc!=6)
                throw std::runtime_error("expected --max-blocks N");
            parsed=0;max_blocks=std::stoul(argv[5],&parsed);
            if(parsed!=std::string(argv[5]).size() || max_blocks>9)
                throw std::runtime_error("max-blocks must be 0..9");
        }
        if(full_inference && max_blocks!=9)
            throw std::runtime_error("performance mode always runs the complete 9-block network");
        configure_resnet20_levels(mode);
        ReluFixture relu(argv[2]);
        if(conv_input_q()>relu_output_q())
            throw std::logic_error("ResNet20 convolution starts above the ReLU output");
        std::cout<<"RESNET20_LEVELS"<<resnet20_levels_summary()
            <<" removed_q_prime_index="<<removed_q_prime<<'\n';
        auto fixture=load_application_network_fixture(image);
        std::string profile="q43-manual",dataset="grid";
        char *args[]={argv[0],argv[1],profile.data(),dataset.data(),argv[2]};
        return run_bootstrap_baseline(5,args,[&](const BaselineMetadata &m) {
            check_continuation_metadata(m,relu);
            if(fixture.blocks.size()!=9 || fixture.stem_output.size()!=16384 ||
                fixture.reference_logits.size()!=10)
                throw std::runtime_error("ResNet20 fixture is incomplete");
            std::cout<<"NETWORK_METADATA topology_blocks=9 bootstrap_points=18"
                <<resnet20_levels_summary()
                <<" oracle=independent_original_CHW input_boundary=40 status=PASS\n";
        },{},nullptr,true,[&](const BaselineSession &session) {
#ifdef POSEIDON_S2C_FIRST_ENABLE_TIMING
            if(full_inference)
                return network_probe::ContinuousNetwork(session,relu,fixture).run();
#endif
            return network_probe::Network(session,relu,fixture).run(max_blocks);
        });
    } catch(const std::exception &e) {std::cerr<<"ERROR "<<e.what()<<'\n';return 2;}
}

#ifndef POSEIDON_S2C_FIRST_RESNET20_LIBRARY
int main(int argc,char **argv) {
    return run_s2c_first_resnet20_application(argc,argv);
}
#endif
