#pragma once
// Adapter for the unchanged application Conv source. The host mode models
// decoded SIMD arithmetic, NOT CKKS noise or encryption. The isolated resident
// GPU path supplies per-level KeySwitch backends and batches sibling rotations
// through one hoisted decomposition; staged diagnostics may still supply the
// original evaluator/key pair directly.
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <limits>
#include <optional>

#include "poseidon/gpu/gpu_opt_flags.h"

namespace poseidon::benchmark::resnet20_gpu::core {
class DiagnosticConvRuntime {
public:
    using InputEncryptor=std::function<CT(const std::vector<double> &)>;
    struct RotationBackend {
        GpuEvaluator *evaluator;
        const GpuGaloisKeysData *keys;
        GpuDoubleHoistWorkspace *workspace;
    };
    using RotationBackendResolver=std::function<RotationBackend(std::size_t)>;
    // Prepared Conv-only batching: references existing resident operands;
    // never postpones a rescale, rotation, mask, or other consumer operation.
    struct PendingPlainProducts {
        std::vector<std::shared_ptr<CT>> sources;
        std::vector<const GpuPlaintextData *> plains;
    };
    struct DeviceCiphertext {
        gpu::GpuCiphertextMeta meta;
        std::shared_ptr<CT> gpu;
        std::shared_ptr<Values> values;
        std::shared_ptr<PendingPlainProducts> pending;
    };
    const BaselineMetadata &m;
    GpuEvaluator *eval=nullptr;
    const GpuGaloisKeysData *keys=nullptr;
    InputEncryptor input_encryptor;
    RotationBackendResolver rotation_backend;
    mutable std::map<std::size_t,std::set<int>> rotations;
    mutable std::map<std::string,int> counts;
    enum class PreparedMode { uncached, capture, replay };
    struct CachedPlain {
        std::size_t q_count;
        double scale;
        std::unique_ptr<GpuPlaintextData> data;
    };
    mutable PreparedMode prepared_mode=PreparedMode::uncached;
    mutable std::vector<CachedPlain> prepared_plains;
    mutable std::vector<std::shared_ptr<CT>> prepared_inputs;
    mutable std::size_t prepared_plain_index=0,prepared_input_index=0;
    mutable std::unique_ptr<GpuPlaintextData> transient_plain;
    struct PlainBatchStats {
        std::size_t chains=0,terms=0,calls=0,exact_checks=0,exact_residues=0,pending_terms=0;
    };
    bool plain_batch_enabled=false;
    // Optional scheduling boundary: a contiguous range of complete output
    // groups. Partial results retain both mask levels; the caller merges
    // them before the original two rescales and the single BN bias.
    std::size_t conv_group_begin=0,conv_group_end=std::numeric_limits<std::size_t>::max();
    bool conv_return_partial=false;
    mutable PlainBatchStats plain_batch_stats;
    // Kernel products (at q_last) and merged placement masks (at q_{last-1}).
    bool batch_eligible(const DeviceCiphertext &x,double scale) const {
        if(!plain_batch_enabled || !eval || prepared_mode==PreparedMode::uncached || x.meta.q_count<2)
            return false;
        const auto q=x.meta.q_count;
        const auto &primes=m.ctx.parameters_literal()->q();
        if(scale==double(primes.at(q-1).value()))return true;
        return merged_output_masks() && q==static_cast<std::size_t>(conv_input_q()) &&
            scale==double(primes.at(q-2).value());
    }
    // One placement mask level instead of a support mask and a selector
    // (gpu_multiplexed_tensor.cpp, replicated convolution).
    bool merged_output_masks() const {return conv_merged_masks;}
    // POSEIDON_OPT_CONV_STREAMS=N: issue the merged-mask convolution's
    // independent output groups (and its replica placements) on N CUDA
    // streams. Only the GPU path of a whole convolution; 1 = unchanged.
    // The first (prepared capture) execution stays single-stream: it builds
    // lazily created device tables on whichever stream first uses them.
    std::size_t conv_lanes() const {
        if(!eval || conv_return_partial || prepared_mode!=PreparedMode::replay)return 1;
        const int value=gpu::opt_flag_value(gpu::OptFlag::ConvStreams);
        return value>1?std::min<std::size_t>(static_cast<std::size_t>(value),8):1;
    }
    void flush_plain_batch(const DeviceCiphertext &destination) const {
        if(!destination.pending || destination.pending->sources.empty())return;
        auto &batch=*destination.pending;
        std::vector<const CT *> sources;
        for(const auto &source:batch.sources)sources.push_back(source.get());
        const bool accumulate=!destination.gpu->empty();
        CT reference;
        // Mandatory same-ciphertext, same-plaintext exact check during offline
        // preparation only. Replay performs no downloads or synchronization.
        if(prepared_mode==PreparedMode::capture) {
            std::size_t begin=0;
            if(accumulate)eval->drop_modulus(*destination.gpu,reference,destination.meta.parms_id);
            else {eval->multiply_plain(*sources[0],*batch.plains[0],reference);begin=1;}
            for(std::size_t i=begin;i<sources.size();++i)
                eval->multiply_plain_accumulate(*sources[i],*batch.plains[i],reference);
        }
        eval->multiply_plain_sum_q_prefix(sources,batch.plains,*destination.gpu,accumulate);
        ++plain_batch_stats.calls;
        if(prepared_mode==PreparedMode::capture) {
            plain_batch_stats.exact_residues+=require_exact_ciphertexts(
                m.ctx,*destination.gpu,reference,"Conv plain batch");
            ++plain_batch_stats.exact_checks;
        }
        plain_batch_stats.pending_terms-=sources.size();
        batch.sources.clear();batch.plains.clear();
    }
    void enqueue_plain_product(const DeviceCiphertext &x,const GpuPlaintextData &p,
        DeviceCiphertext &destination) const {
        destination.pending->sources.push_back(x.gpu);
        destination.pending->plains.push_back(&p);
        ++plain_batch_stats.terms;++plain_batch_stats.pending_terms;
        if(destination.pending->sources.size()==9)flush_plain_batch(destination);
    }
    explicit DiagnosticConvRuntime(const BaselineMetadata &metadata,
        GpuEvaluator *e=nullptr,const GpuGaloisKeysData *k=nullptr,
        InputEncryptor encryptor={},RotationBackendResolver resolver={})
        :m(metadata),eval(e),keys(k),input_encryptor(std::move(encryptor)),
        rotation_backend(std::move(resolver)) {
        if (bool(e)!=bool(k)) throw std::runtime_error("evaluator/keys must be supplied together");
        if(input_encryptor && !eval)throw std::runtime_error("input encryptor requires GPU mode");
        if(rotation_backend && !eval)throw std::runtime_error("rotation resolver requires GPU mode");
    }
    void begin_prepared_capture() const {
        if(!eval || prepared_mode!=PreparedMode::uncached)
            throw std::logic_error("invalid prepared Conv capture state");
        if(plain_batch_stats.pending_terms)throw std::logic_error("unflushed Conv products");
        plain_batch_stats={};
        prepared_plains.clear();prepared_inputs.clear();transient_plain.reset();
        prepared_plain_index=prepared_input_index=0;prepared_mode=PreparedMode::capture;
    }
    void finish_prepared_capture() const {
        if(prepared_mode!=PreparedMode::capture || plain_batch_stats.pending_terms)
            throw std::logic_error("prepared Conv capture is not active");
        prepared_mode=PreparedMode::uncached;
    }
    void begin_prepared_replay() const {
        if(!eval || prepared_mode!=PreparedMode::uncached || prepared_plains.empty())
            throw std::logic_error("prepared Conv cache is unavailable");
        if(plain_batch_stats.pending_terms)throw std::logic_error("unflushed Conv products");
        plain_batch_stats={};
        transient_plain.reset();prepared_plain_index=prepared_input_index=0;
        prepared_mode=PreparedMode::replay;
    }
    void finish_prepared_replay() const {
        if(prepared_mode!=PreparedMode::replay ||
            prepared_plain_index!=prepared_plains.size() ||
            prepared_input_index!=prepared_inputs.size() || plain_batch_stats.pending_terms)
            throw std::logic_error("prepared Conv replay differs from captured plan");
        prepared_mode=PreparedMode::uncached;
    }
    std::size_t prepared_plaintext_count() const {return prepared_plains.size();}
    std::size_t prepared_input_count() const {return prepared_inputs.size();}
    std::size_t slot_count() const {return 32768;}
    // During prepared replay plain() returns the captured plaintext and only
    // checks the vector length, so layout code may skip building slot values
    // (POSEIDON_S2C_REPLAY_SKIP_SLOTS=0 keeps building them, for A/B).
    bool replay_skips_slots() const {
        static const bool enabled=[] {
            const char *raw=std::getenv("POSEIDON_S2C_REPLAY_SKIP_SLOTS");
            return !(raw && *raw && std::string(raw)=="0");
        }();
        return enabled && eval && prepared_mode==PreparedMode::replay;
    }
    const std::vector<double> &replay_placeholder() const {
        static const std::vector<double> placeholder(32768,0.0);
        return placeholder;
    }
    parms_id_type id(std::size_t q) const {return m.ctx.crt_context()->parms_id_map().at(q-1);}
    // q=0: the ReLU output level, where an activation enters a layer.
    DeviceCiphertext host(const Values &v,std::size_t q=0,double scale=std::exp2(40)) const {
        if(!q)q=static_cast<std::size_t>(relu_output_q());
        if (eval || v.size()!=slot_count()) throw std::runtime_error("invalid plaintext probe input");
        DeviceCiphertext x;x.meta.q_count=q;x.meta.scale=scale;x.meta.parms_id=id(q);
        x.values=std::make_shared<Values>(v);return x;
    }
    DeviceCiphertext device(CT x) const {
        if (!eval) throw std::runtime_error("cannot inject GPU input into plaintext probe");
        DeviceCiphertext out;out.meta=x.meta;out.gpu=std::make_shared<CT>(std::move(x));return out;
    }
    void validate(const DeviceCiphertext &x,bool materialize=true) const {
        if (bool(x.gpu)!=bool(eval) || bool(x.values)==bool(eval) || !x.meta.q_count ||
            x.meta.parms_id!=id(x.meta.q_count) || !std::isfinite(x.meta.scale) || x.meta.scale<=0)
            throw std::runtime_error("invalid probe ciphertext/mode");
        if(materialize)flush_plain_batch(x);
    }
    void aligned(const DeviceCiphertext &a,const DeviceCiphertext &b) const {
        validate(a);validate(b);
        if(a.meta.q_count!=b.meta.q_count || std::abs(std::log2(a.meta.scale/b.meta.scale))>1e-8)
            throw std::runtime_error("Conv operands not Q/scale aligned");
    }
    double modulus_value_from_end(const DeviceCiphertext &x,std::size_t offset) const {
        validate(x);if(offset>=x.meta.q_count)throw std::runtime_error("modulus offset out of range");
        return m.ctx.parameters_literal()->q().at(x.meta.q_count-1-offset).value();
    }
    double last_modulus_value(const DeviceCiphertext &x) const {return modulus_value_from_end(x,0);}
    DeviceCiphertext drop_to_q_count(const DeviceCiphertext &x,std::size_t q) const {
        validate(x);if(!q || q>x.meta.q_count)throw std::runtime_error("invalid modulus drop");
        ++counts["drop_or_clone"];
        if(eval){CT y;eval->drop_modulus(*x.gpu,y,id(q));return device(std::move(y));}
        return host(*x.values,q,x.meta.scale);
    }
    DeviceCiphertext add(const DeviceCiphertext &a,const DeviceCiphertext &b) const {
        aligned(a,b);++counts["add"];
        if(eval){CT y;eval->add(*a.gpu,*b.gpu,y);return device(std::move(y));}
        auto y=host(*a.values,a.meta.q_count,a.meta.scale);
        for(std::size_t i=0;i<slot_count();++i)(*y.values)[i]+=(*b.values)[i];return y;
    }
    DeviceCiphertext add_aligned(const DeviceCiphertext &a,const DeviceCiphertext &b) const {
        const auto q=std::min(a.meta.q_count,b.meta.q_count);
        return add(drop_to_q_count(a,q),drop_to_q_count(b,q));
    }
    const GpuPlaintextData &plain(const DeviceCiphertext &x,const std::vector<double> &v,double s) const {
        if(!eval || v.size()!=slot_count() || !(s>0) || !std::isfinite(s))
            throw std::runtime_error("invalid GPU plaintext");
        if(prepared_mode==PreparedMode::replay) {
            if(prepared_plain_index>=prepared_plains.size())
                throw std::logic_error("prepared plaintext replay exceeded captured plan");
            auto &cached=prepared_plains[prepared_plain_index++];
            if(cached.q_count!=x.meta.q_count || cached.scale!=s)
                throw std::logic_error("prepared plaintext metadata differs from captured plan");
            return *cached.data;
        }
        Plaintext p;m.encoder.encode(v,x.meta.parms_id,s,p);
        auto uploaded=std::make_unique<GpuPlaintextData>(
            GpuUploader::upload_plaintext(p,x.gpu->fields_.at(0).device_id));
        if(prepared_mode==PreparedMode::capture) {
            prepared_plains.push_back({x.meta.q_count,s,std::move(uploaded)});
            return *prepared_plains.back().data;
        }
        transient_plain=std::move(uploaded);return *transient_plain;
    }
    DeviceCiphertext multiply_plain(const DeviceCiphertext &x,const std::vector<double> &v,double s) const {
        validate(x);if(v.size()!=slot_count() || !(s>0) || !std::isfinite(s))throw std::runtime_error("invalid plaintext");
        ++counts["multiply_plain"];
        if(batch_eligible(x,s)) {
            DeviceCiphertext out;out.meta=x.meta;out.meta.scale*=s;
            out.gpu=std::make_shared<CT>();
            out.pending=std::make_shared<PendingPlainProducts>();
            ++plain_batch_stats.chains;
            enqueue_plain_product(x,plain(x,v,s),out);return out;
        }
        if(eval){CT y;eval->multiply_plain(*x.gpu,plain(x,v,s),y);return device(std::move(y));}
        auto y=host(*x.values,x.meta.q_count,x.meta.scale*s);
        for(std::size_t i=0;i<slot_count();++i)(*y.values)[i]*=v[i];return y;
    }
    void multiply_plain_accumulate(const DeviceCiphertext &x,const std::vector<double> &v,
        double s,DeviceCiphertext &destination) const {
        validate(x);validate(destination,false);
        if(x.meta.q_count!=destination.meta.q_count || v.size()!=slot_count() || !(s>0) ||
            !std::isfinite(s) || std::abs(std::log2(x.meta.scale*s/destination.meta.scale))>1e-8)
            throw std::runtime_error("invalid fused accumulation alignment");
        ++counts["multiply_plain_accumulate"];
        if(eval){
            if(!destination.gpu.unique())destination=drop_to_q_count(destination,destination.meta.q_count);
            if(destination.pending && batch_eligible(x,s)) {
                enqueue_plain_product(x,plain(x,v,s),destination);return;
            }
            flush_plain_batch(destination);
            eval->multiply_plain_accumulate(*x.gpu,plain(x,v,s),*destination.gpu);
            destination.meta=destination.gpu->meta;
        }else{
            if(!destination.values.unique())destination.values=std::make_shared<Values>(*destination.values);
            for(std::size_t i=0;i<slot_count();++i)(*destination.values)[i]+=(*x.values)[i]*static_cast<long double>(v[i]);
        }
    }
    DeviceCiphertext rescale(const DeviceCiphertext &x,std::size_t count) const {
        validate(x);if(!count || count>=x.meta.q_count)throw std::runtime_error("invalid rescale count");
        counts["rescale"]+=count;
        if(eval){
            CT y;
            if(count>1)eval->rescale_many(*x.gpu,y,static_cast<std::uint32_t>(count));
            else eval->rescale(*x.gpu,y);
            return device(std::move(y));
        }
        double s=x.meta.scale;for(std::size_t i=0;i<count;++i)s/=modulus_value_from_end(x,i);
        return host(*x.values,x.meta.q_count-count,s);
    }
    DeviceCiphertext multiply_plain_rescale(const DeviceCiphertext &x,const std::vector<double> &v) const {
        return rescale(multiply_plain(x,v,last_modulus_value(x)),1);
    }
    DeviceCiphertext add_plain(const DeviceCiphertext &x,const std::vector<double> &v) const {
        validate(x);if(v.size()!=slot_count())throw std::runtime_error("invalid add_plain shape");
        ++counts["add_plain"];
        if(eval){CT y;eval->add_plain(*x.gpu,plain(x,v,x.meta.scale),y);return device(std::move(y));}
        auto y=host(*x.values,x.meta.q_count,x.meta.scale);
        for(std::size_t i=0;i<slot_count();++i)(*y.values)[i]+=v[i];return y;
    }
    DeviceCiphertext rotate_composed(const DeviceCiphertext &x,long long requested) const {
        validate(x);int step=(requested%32768+32768)%32768;
        if(!step)return drop_to_q_count(x,x.meta.q_count);
        rotations[x.meta.q_count].insert(step);++counts["rotate"];
        if(eval){
            CT y;
            if(rotation_backend) {
                auto backend=rotation_backend(x.meta.q_count);
                backend.evaluator->rotate(*x.gpu,step,*backend.keys,y);
            } else eval->rotate(*x.gpu,step,*keys,y);
            return device(std::move(y));
        }
        auto y=host(*x.values,x.meta.q_count,x.meta.scale);
        for(std::size_t i=0;i<slot_count();++i)(*y.values)[i]=(*x.values)[(i+step)%slot_count()];return y;
    }
    std::vector<DeviceCiphertext> rotate_many_composed(const DeviceCiphertext &x,
        const std::vector<long long> &steps) const {
        if(!eval || !rotation_backend) {
            std::vector<DeviceCiphertext> out;out.reserve(steps.size());
            for(auto step:steps)out.push_back(rotate_composed(x,step));
            return out;
        }
        validate(x);
        std::vector<DeviceCiphertext> result(steps.size());
        std::vector<int> direct_steps;
        std::vector<std::size_t> direct_indices;
        direct_steps.reserve(steps.size());direct_indices.reserve(steps.size());
        for(std::size_t index=0;index<steps.size();++index) {
            const int step=(steps[index]%32768+32768)%32768;
            if(!step) {
                result[index]=drop_to_q_count(x,x.meta.q_count);
                continue;
            }
            rotations[x.meta.q_count].insert(step);++counts["rotate"];
            direct_steps.push_back(step);direct_indices.push_back(index);
        }
        if(!direct_steps.empty()) {
            auto backend=rotation_backend(x.meta.q_count);
            if(!backend.evaluator || !backend.keys || !backend.workspace)
                throw std::logic_error("incomplete hoisted rotation backend");
            std::vector<CT> rotated;
            backend.evaluator->rotate_many_hoisted(*x.gpu,direct_steps,
                *backend.keys,*backend.workspace,rotated);
            if(rotated.size()!=direct_steps.size())
                throw std::logic_error("hoisted rotation output count mismatch");
            for(std::size_t index=0;index<rotated.size();++index)
                result[direct_indices[index]]=device(std::move(rotated[index]));
        }
        return result;
    }
    DeviceCiphertext rotate_many_sum_with_identity(const DeviceCiphertext &x,
        const std::vector<long long> &steps) const {
        if(!eval || !rotation_backend || steps.empty()) {
            auto acc=drop_to_q_count(x,x.meta.q_count);
            auto copies=rotate_many_composed(x,steps);
            for(auto &copy:copies)acc=add(acc,copy);
            return acc;
        }
        validate(x);
        std::vector<int> direct_steps;
        direct_steps.reserve(steps.size());
        for(auto requested:steps) {
            const int step=(requested%32768+32768)%32768;
            if(!step) {
                auto acc=drop_to_q_count(x,x.meta.q_count);
                auto copies=rotate_many_composed(x,steps);
                for(auto &copy:copies)acc=add(acc,copy);
                return acc;
            }
            direct_steps.push_back(step);
        }
        ++counts["drop_or_clone"];
        for(int step:direct_steps) {
            rotations[x.meta.q_count].insert(step);
            ++counts["rotate"];
            ++counts["add"];
        }
        auto backend=rotation_backend(x.meta.q_count);
        if(!backend.evaluator || !backend.keys || !backend.workspace)
            throw std::logic_error("incomplete hoisted rotation backend");
        CT out;
        backend.evaluator->rotate_many_hoisted_sum_with_identity(
            *x.gpu,direct_steps,*backend.keys,*backend.workspace,out);
        return device(std::move(out));
    }
    void rotate_same_step_add_batch(std::vector<DeviceCiphertext> &accs,long long requested) const {
        if(accs.empty())return;
        for(std::size_t i=0;i<accs.size();++i) {
            validate(accs[i]);
            if(i>0)aligned(accs[0],accs[i]);
        }
        const int step=(requested%32768+32768)%32768;
        const std::size_t q=accs[0].meta.q_count;
        for(std::size_t i=0;i<accs.size();++i) {
            if(!step)++counts["drop_or_clone"];
            else {rotations[q].insert(step);++counts["rotate"];}
            ++counts["add"];
        }
        if(eval) {
            GpuEvaluator *rot_eval=eval;
            const GpuGaloisKeysData *rot_keys=keys;
            if(step && rotation_backend) {
                auto backend=rotation_backend(q);
                if(!backend.evaluator || !backend.keys)
                    throw std::logic_error("incomplete rotation backend");
                rot_eval=backend.evaluator;rot_keys=backend.keys;
            }
            std::vector<const CT *> ptrs;ptrs.reserve(accs.size());
            for(const auto &acc:accs)ptrs.push_back(acc.gpu.get());
            std::vector<CT> outs;
            rot_eval->rotate_same_step_batch(ptrs,step,*rot_keys,outs,&ptrs);
            if(outs.size()!=accs.size())throw std::logic_error("batch rotate add count mismatch");
            for(std::size_t i=0;i<accs.size();++i)accs[i]=device(std::move(outs[i]));
            return;
        }
        for(auto &acc:accs) {
            Values next(slot_count());
            for(std::size_t s=0;s<slot_count();++s)
                next[s]=(*acc.values)[s]+(*acc.values)[(s+step)%slot_count()];
            acc=host(next,acc.meta.q_count,acc.meta.scale);
        }
    }
    std::vector<DeviceCiphertext> rotate_distinct_steps_batch(
        const std::vector<DeviceCiphertext> &xs,
        const std::vector<long long> &requested_steps) const {
        if(xs.size()!=requested_steps.size())
            throw std::invalid_argument("rotate_distinct_steps_batch size mismatch");
        if(xs.empty())return {};
        for(std::size_t i=0;i<xs.size();++i) {
            validate(xs[i]);
            if(i>0 && xs[i].meta.q_count!=xs[0].meta.q_count)
                throw std::runtime_error("rotate_distinct_steps_batch Q mismatch");
        }
        const std::size_t q=xs[0].meta.q_count;
        std::vector<int> norm_steps(xs.size(),0);
        bool any_nonzero=false;
        for(std::size_t i=0;i<xs.size();++i) {
            const int step=(requested_steps[i]%32768+32768)%32768;
            norm_steps[i]=step;
            if(!step)++counts["drop_or_clone"];
            else {any_nonzero=true;rotations[q].insert(step);++counts["rotate"];}
        }
        if(eval) {
            GpuEvaluator *rot_eval=eval;
            const GpuGaloisKeysData *rot_keys=keys;
            if(any_nonzero && rotation_backend) {
                auto backend=rotation_backend(q);
                if(!backend.evaluator || !backend.keys)
                    throw std::logic_error("incomplete rotation backend");
                rot_eval=backend.evaluator;rot_keys=backend.keys;
            }
            std::vector<const CT *> ptrs;ptrs.reserve(xs.size());
            for(const auto &x:xs)ptrs.push_back(x.gpu.get());
            std::vector<CT> outs;
            rot_eval->rotate_distinct_steps_batch(ptrs,norm_steps,*rot_keys,outs);
            if(outs.size()!=xs.size())throw std::logic_error("batch distinct rotate count mismatch");
            std::vector<DeviceCiphertext> result;result.reserve(outs.size());
            for(auto &out:outs)result.push_back(device(std::move(out)));
            return result;
        }
        std::vector<DeviceCiphertext> result;result.reserve(xs.size());
        for(std::size_t i=0;i<xs.size();++i) {
            const int step=norm_steps[i];
            if(!step) {
                result.push_back(host(*xs[i].values,xs[i].meta.q_count,xs[i].meta.scale));
            } else {
                Values next(slot_count());
                for(std::size_t s=0;s<slot_count();++s)
                    next[s]=(*xs[i].values)[(s+step)%slot_count()];
                result.push_back(host(next,xs[i].meta.q_count,xs[i].meta.scale));
            }
        }
        return result;
    }
    DeviceCiphertext rotate_distinct_steps_sum(
        const std::vector<DeviceCiphertext> &xs,
        const std::vector<long long> &requested_steps) const {
        if(xs.empty() || xs.size()!=requested_steps.size())
            throw std::invalid_argument("rotate_distinct_steps_sum size mismatch");
        for(std::size_t i=0;i<xs.size();++i) {
            validate(xs[i]);
            if(i>0)aligned(xs[0],xs[i]);
        }
        const std::size_t q=xs[0].meta.q_count;
        std::vector<int> norm_steps(xs.size(),0);
        bool any_nonzero=false;
        for(std::size_t i=0;i<xs.size();++i) {
            const int step=(requested_steps[i]%32768+32768)%32768;
            norm_steps[i]=step;
            if(step) {any_nonzero=true;rotations[q].insert(step);++counts["rotate"];}
        }
        counts["add"]+=static_cast<int>(xs.size()-1);
        if(eval) {
            GpuEvaluator *rot_eval=eval;
            const GpuGaloisKeysData *rot_keys=keys;
            if(any_nonzero && rotation_backend) {
                auto backend=rotation_backend(q);
                if(!backend.evaluator || !backend.keys)
                    throw std::logic_error("incomplete rotation backend");
                rot_eval=backend.evaluator;rot_keys=backend.keys;
            }
            std::vector<const CT *> ptrs;ptrs.reserve(xs.size());
            for(const auto &x:xs)ptrs.push_back(x.gpu.get());
            CT out;
            rot_eval->rotate_distinct_steps_sum(ptrs,norm_steps,*rot_keys,out);
            return device(std::move(out));
        }
        Values sum(slot_count(),Complex(0,0));
        for(std::size_t i=0;i<xs.size();++i) {
            const int step=norm_steps[i];
            for(std::size_t s=0;s<slot_count();++s)
                sum[s]+=(*xs[i].values)[(s+step)%slot_count()];
        }
        return host(sum,xs[0].meta.q_count,xs[0].meta.scale);
    }
    DeviceCiphertext encrypt(const std::vector<double> &slots) const {
        if(!input_encryptor && prepared_mode!=PreparedMode::replay)
            throw std::runtime_error("intermediate encryption forbidden in Conv probe");
        if(slots.size()!=slot_count())throw std::runtime_error("input encryption slot mismatch");
        ++counts["input_encrypt"];
        if(prepared_mode==PreparedMode::replay) {
            if(prepared_input_index>=prepared_inputs.size())
                throw std::logic_error("prepared input replay exceeded captured plan");
            DeviceCiphertext out;out.gpu=prepared_inputs[prepared_input_index++];out.meta=out.gpu->meta;
            return out;
        }
        auto uploaded=std::make_shared<CT>(input_encryptor(slots));
        if(prepared_mode==PreparedMode::capture)prepared_inputs.push_back(uploaded);
        DeviceCiphertext out;out.gpu=std::move(uploaded);out.meta=out.gpu->meta;return out;
    }
    std::vector<std::complex<double>> decrypt(const DeviceCiphertext &) const {
        throw std::runtime_error("decryption forbidden inside application Conv source");
    }
};
} // namespace

// Distinct types avoid an ODR collision with the independent original CHW TU.
// Only names/types are substituted; all Conv masks, rotations and rescale
// placement are compiled directly from the unchanged application source.
#define GpuCkksRuntime DiagnosticConvRuntime
#define GpuMultiplexedTensor DiagnosticConvTensor
#define POSEIDON_S2C_FIRST_CONV_ADAPTER
#include "gpu_multiplexed_tensor.cpp"
#undef POSEIDON_S2C_FIRST_CONV_ADAPTER
#undef GpuMultiplexedTensor
#undef GpuCkksRuntime
