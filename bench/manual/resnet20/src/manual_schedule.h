#pragma once

#include <algorithm>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>
#include <nlohmann/json.hpp>
#include "peer_transfer.h"

// Included after the hand-written application's Runtime and key factory.
namespace network_probe {

struct ManualSchedule {
    std::string id="single";
    int devices=1;
    bool evalmod_parallel=false;
    bool async_transfers=false;
    bool replicated_prefix=false;
    std::vector<std::size_t> linear_levels;
    std::vector<std::size_t> groups,cuts;

    explicit ManualSchedule(const ApplicationNetworkFixture &fixture) {
        for(const auto &block:fixture.blocks)
            for(const auto *layer:{&block.conv1,&block.conv2}) {
                const auto span=std::size_t(layer->input_h)*layer->input_w*layer->input_channels;
                if(!span || 32768%span)throw std::logic_error("unsupported convolution packing");
                const auto replicas=32768/span;
                groups.push_back((layer->output_channels+replicas-1)/replicas);
            }
        cuts.assign(groups.size(),0);
        const char *path=std::getenv("POSEIDON_S2C_SCHEDULE");
        if(path && *path) {
            std::ifstream input(path);
            if(!input)throw std::runtime_error("cannot open hand-written schedule");
            const auto plan=nlohmann::json::parse(input);
            const std::set<std::string> fields={"format_version","model","schedule_id","device_count","conv_cuts","evalmod_parallel","async_transfers","linear_levels","replicated_prefix"};
            for(auto it=plan.begin();it!=plan.end();++it)
                if(!fields.count(it.key()))throw std::invalid_argument("unknown hand-written schedule field: "+it.key());
            if(plan.at("format_version")!=1 || plan.at("model")!="resnet20-s2c-first")
                throw std::invalid_argument("unsupported hand-written schedule format/model");
            id=plan.at("schedule_id").get<std::string>();
            if(id.empty() || id.size()>80 || id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)
                throw std::invalid_argument("invalid schedule_id");
            if(!plan.at("device_count").is_number_integer())throw std::invalid_argument("device_count must be an integer");
            devices=plan.at("device_count").get<int>();
            if(plan.contains("evalmod_parallel") && !plan.at("evalmod_parallel").is_boolean())
                throw std::invalid_argument("evalmod_parallel must be boolean");
            evalmod_parallel=plan.value("evalmod_parallel",false);
            async_transfers=plan.value("async_transfers",false);
            replicated_prefix=plan.value("replicated_prefix",false);
            if(plan.contains("linear_levels")) {
                if(!plan["linear_levels"].is_array())throw std::invalid_argument("linear_levels must be an array");
                for(const auto &q:plan["linear_levels"])
                    if(!q.is_number_integer() || q.get<int>()<0)
                        throw std::invalid_argument("linear_levels must contain nonnegative integers");
            }
            linear_levels=plan.value("linear_levels",std::vector<std::size_t>{});
            const std::size_t top_q=static_cast<std::size_t>(chain_total_q);
            const std::set<std::size_t> supported{4,5,6,top_q-2,top_q-1,top_q};
            std::set<std::size_t> unique;
            for(auto q:linear_levels)
                if(!supported.count(q) || !unique.insert(q).second)
                    throw std::invalid_argument("linear_levels must be unique Boot matrix Q levels");
            if(replicated_prefix && (!evalmod_parallel || !linear_levels.empty()))
                throw std::invalid_argument("replicated prefix requires parallel EvalMod and unsplit matrices");
            const auto &items=plan.at("conv_cuts");
            if(!items.is_array() || items.size()!=cuts.size())throw std::invalid_argument("conv_cuts must cover all 18 convolutions");
            bool split=false;
            for(std::size_t i=0;i<cuts.size();++i) {
                if(!items[i].is_number_integer() || items[i].get<int>()<0)
                    throw std::invalid_argument("conv_cuts must be nonnegative integers");
                cuts[i]=items[i].get<std::size_t>();
                if(cuts[i]>=groups[i])throw std::invalid_argument("a split must leave nonempty groups on both GPUs");
                split|=cuts[i]!=0;
            }
            if((devices!=1 && devices!=2) || (split || evalmod_parallel || !linear_levels.empty())!=(devices==2) || (async_transfers && devices!=2))
                throw std::invalid_argument("device_count must match the convolution split decisions");
        }
        if(devices==2 && !conv_merged_masks)
            throw std::invalid_argument("dual-GPU hand-written scheduling requires the merged-mask chain");
        std::cout<<"MANUAL_SCHEDULE id="<<id<<" devices="<<devices
            <<" conv_cuts="<<nlohmann::json(cuts).dump()
            <<" output_groups="<<nlohmann::json(groups).dump()
            <<" evalmod_parallel="<<(evalmod_parallel?"true":"false")
            <<" async_transfers="<<(async_transfers?"true":"false")
            <<" replicated_prefix="<<(replicated_prefix?"true":"false")
            <<" linear_levels="<<nlohmann::json(linear_levels).dump()
            <<" merge_before_rescale=true"<<std::endl;
    }
};

class ManualPeer {
    std::unique_ptr<BaselinePool> pool;
    std::unique_ptr<GpuParameterData> parameters;
    std::unique_ptr<ApplicationKeySwitchRuntime> rotation_keys;
    GpuGaloisKeysData no_keys;
    GpuBootstrapData evalmod_data;
    GpuRelinKeysData evalmod_keys;
    GpuBootstrapWorkspace evalmod_workspace;
    std::optional<GpuBootstrapProfile> full_profile;
    std::map<std::size_t,std::pair<GpuMatrixPlainQP,GpuMatrixPlainQP>> linear_views;
    bool replicated_prefix=false;
    bool prefix_pending=false;
    CT prefix_output;
    CT returning_source;
    cudaStream_t peer_stream=nullptr;
    std::size_t evalmod_output_q=0;
    std::unique_ptr<poseidon::benchmark::s2c_first::PeerCipherTransfer> transfer;

    void account_transfer(const CT &ct) {
        transfer_bytes += 2 * ct.meta.degree * ct.meta.q_count * sizeof(GpuWord);
        ++transfer_calls;
    }

public:
    std::unique_ptr<GpuEvaluator> eval;
    std::vector<std::unique_ptr<Runtime>> convs;
    std::uint64_t transfer_bytes=0,transfer_calls=0;

    ManualPeer(const BaselineSession &s,const ManualSchedule &schedule,
        const std::set<int> &steps,bool plain_batch,
        const GpuBootstrapData &boot,const GpuResNet20ManualOptions &options)
        :replicated_prefix(schedule.replicated_prefix),
         evalmod_output_q(boot.eval_mod.output_q_count) {
        int devices=0;gpu_check_cuda(cudaGetDeviceCount(&devices),"peer device count");
        if(devices<2)throw std::runtime_error("the schedule requires two visible GPUs");
        gpu_check_cuda(cudaSetDevice(1),"peer initialization device");
        gpu_check_cuda(cudaStreamCreateWithFlags(&peer_stream,cudaStreamNonBlocking),"peer execution stream");
        poseidon::gpu::set_device_execution_stream_override(1,peer_stream);
        const std::size_t desired_mib = (schedule.linear_levels.empty() && !replicated_prefix) ? 12288 : 22528;
        std::size_t free=0,total=0;gpu_check_cuda(cudaMemGetInfo(&free,&total),"peer free memory");
        const std::size_t headroom = std::size_t(768) << 20;
        if(free <= headroom + (std::size_t(4096) << 20))
            throw std::runtime_error("peer GPU has insufficient free memory");
        const std::size_t max_safe = (free - headroom) & ~((std::size_t(256) << 20) - 1);
        const std::size_t bytes = std::min(desired_mib << 20, max_safe);
        pool=std::make_unique<BaselinePool>(bytes,bytes);
        const std::size_t top_q = static_cast<std::size_t>(chain_total_q);
        const std::size_t conv_q = static_cast<std::size_t>(conv_input_q());
        std::vector<std::size_t> levels{conv_q, conv_q - 1, 6};
        std::sort(levels.rbegin(), levels.rend());
        levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
        if(schedule.evalmod_parallel || !schedule.linear_levels.empty()) {
            levels.clear();
            for(std::size_t q=top_q;q>0;--q)levels.push_back(q);
        }
        parameters=std::make_unique<GpuParameterData>(s.metadata.ctx,1,levels);
        const std::size_t evalmod_in_q = boot.eval_mod.input_offset_plaintext.meta.q_count
            ? boot.eval_mod.input_offset_plaintext.meta.q_count : (top_q - 4);
        if(schedule.evalmod_parallel)for(std::size_t q=2;q<=evalmod_in_q;++q)
            if(parameters->get_next_level(s.metadata.ctx.crt_context()->parms_id_map().at(q-1)).q_count!=q-1)
                throw std::logic_error("peer EvalMod rescale chain is incomplete or unordered");
        eval=std::make_unique<GpuEvaluator>(*parameters);
        if(std::any_of(schedule.cuts.begin(),schedule.cuts.end(),[](auto cut){return cut!=0;})) {
            const auto p=FixedDnum2ApplicationKeys::special_modulus_count(conv_q);
            rotation_keys=s.application_keyswitch(conv_q,p,{conv_q},std::vector<int>(steps.begin(),steps.end()),false,1);
            if(rotation_keys->context.crt_context()->parms_id_map().at(conv_q-1)!=s.metadata.ctx.crt_context()->parms_id_map().at(conv_q-1))
                throw std::logic_error("peer ciphertext parameters differ from the primary GPU");
        }
        convs.resize(schedule.cuts.size());
        for(std::size_t i=0;i<convs.size();++i)if(schedule.cuts[i]) {
            convs[i]=std::make_unique<Runtime>(s.metadata,eval.get(),&no_keys,Runtime::InputEncryptor{},
                [this,conv_q](std::size_t q) {
                    if(q!=conv_q)throw std::logic_error("unexpected peer rotation level");
                    return Runtime::RotationBackend{rotation_keys->gpu_evaluator.get(),
                        &rotation_keys->gpu_galois_keys,&rotation_keys->rotate_many_workspace};
                });
            convs[i]->plain_batch_enabled=plain_batch;
            convs[i]->conv_return_partial=true;
            convs[i]->conv_group_begin=schedule.cuts[i];convs[i]->conv_group_end=schedule.groups[i];
        }
        if(!schedule.linear_levels.empty() || replicated_prefix)prepare_linear(s,schedule,boot,options);
        else if(schedule.evalmod_parallel)prepare_evalmod(s,boot,options);
        gpu_check_cuda(cudaDeviceSynchronize(),"peer preparation completion");
        transfer=std::make_unique<poseidon::benchmark::s2c_first::PeerCipherTransfer>(top_q);
        std::cout<<"MANUAL_PEER_READY route="<<transfer->route_name()
            <<" p2p="<<(transfer->p2p_enabled()?"true":"false")
            <<" pool_MiB="<<(bytes>>20)
            <<" top_q="<<top_q
            <<" evalmod_out_q="<<evalmod_output_q<<std::endl;
        gpu_check_cuda(cudaSetDevice(0),"restore primary device");
    }

    ~ManualPeer() {
        cudaSetDevice(1);
        if(peer_stream)cudaStreamSynchronize(peer_stream);
        prefix_output=CT{};
        returning_source=CT{};
        evalmod_workspace=GpuBootstrapWorkspace{};
        linear_views.clear();full_profile.reset();
        evalmod_data=GpuBootstrapData{};evalmod_keys=GpuRelinKeysData{};
        convs.clear();rotation_keys.reset();eval.reset();parameters.reset();
        transfer.reset();cudaSetDevice(1);
        if(peer_stream) {
            cudaStreamSynchronize(peer_stream);
            poseidon::gpu::set_device_execution_stream_override(1,nullptr);
            cudaStreamDestroy(peer_stream);
            peer_stream=nullptr;
        }
        pool.reset();cudaSetDevice(0);
    }

    void prepare_evalmod(const BaselineSession &s,const GpuBootstrapData &boot,
        const GpuResNet20ManualOptions &options) {
        if(options.level_special_modulus!=GpuResNet20ManualOptions::LevelSpecialModulus::Performance)
            throw std::invalid_argument("parallel EvalMod requires level-aware performance special modulus");
        const auto full_q = s.metadata.ctx.parameters_literal()->q().size();
        const auto full_p = s.metadata.ctx.parameters_literal()->p().size();
        const auto c2s_output_q = boot.eval_mod.input_offset_plaintext.meta.q_count
            ? boot.eval_mod.input_offset_plaintext.meta.q_count : (full_q - 4);
        auto root=s.application_keyswitch(full_q,full_p,{full_q},{},true,1);
        evalmod_keys=std::move(root->gpu_relin_keys);
        std::map<std::size_t,std::shared_ptr<const poseidon::gpu::GpuEvaluationKeyData>> overrides;
        for(const auto q:boot.eval_mod.required_relin_q_counts) {
            const auto p = (q <= options.dnum1_max_q) ? q : (q + 1) / 2;
            auto key=s.application_keyswitch(q,p,{q},{},true,1);
            parameters->adopt_level(key->gpu_parameters->take_level_by_q_count(q));
            auto uploaded=std::make_shared<GpuRelinKeysData>(std::move(key->gpu_relin_keys));
            GpuUploader::prepare_key_views_for_q_counts(*uploaded,{q});
            overrides[q]=std::move(uploaded);
        }
        evalmod_keys.level_keys=std::make_shared<const decltype(overrides)>(std::move(overrides));
        const double working_scale = std::exp2(options.working_log_scale);
        EvalModPoly polynomial(s.metadata.ctx,CosDiscrete,working_scale,0,5,
            options.double_angle,options.k,0,options.sine_degree);
        if(options.full_coefficients)polynomial.enable_full_cosine_coefficients();
        polynomial.set_level_start(static_cast<std::uint32_t>(c2s_output_q - 1));
        const double seed=std::pow(boot.output_scale_multiplier,
            1.0/std::ldexp(1.0,static_cast<int>(options.double_angle)));
        Polynomial coefficients=polynomial.sine_poly();
        for(auto &coefficient:coefficients.data())coefficient*=seed;
        poseidon::gpu::GpuEvalModUploadOptions upload;
        upload.dynamic_rescale=true;upload.polynomial_log_split=options.log_split;
        upload.flat_bsgs_b8=false;upload.virtual_degree_bound=false;upload.lead_leaf_resplit=false;
        evalmod_data.eval_mod=GpuUploader::upload_eval_mod_high_precision(
            polynomial,s.metadata.encoder,s.metadata.ctx.crt_context()->parms_id_map().at(c2s_output_q - 1),
            1,&evalmod_keys,parms_id_zero,1,&coefficients,true,
            std::numeric_limits<std::uint32_t>::max(),polynomial.sqrt_2pi()*seed,NAN,
            true,boot.eval_mod.input_scale,false,upload);
        const auto &actual=evalmod_data.eval_mod;
        if(actual.output_q_count!=boot.eval_mod.output_q_count ||
            actual.output_scale!=boot.eval_mod.output_scale ||
            actual.required_relin_q_counts!=boot.eval_mod.required_relin_q_counts)
            throw std::runtime_error("peer EvalMod plan differs from the primary profile");
        std::cout<<"MANUAL_EVALMOD_PREPARED input_q="<<c2s_output_q
            <<" output_q="<<actual.output_q_count
            <<" degree="<<options.sine_degree
            <<" same_coefficients=true same_key_parameters=true"<<std::endl;
    }

    void parallel_evalmod(const CT &input,const std::function<void()> &real,CT &output) {
        gpu_check_cuda(cudaSetDevice(0),"parallel_evalmod primary");
        const cudaStream_t primary_stream = gpu_execution_stream();
        if(replicated_prefix) {
            if(!prefix_pending)throw std::logic_error("parallel prefix was not launched");
            real();
            transfer->wait_return_on_primary(primary_stream);
            output=std::move(prefix_output);
            returning_source=CT{};
            prefix_pending=false;
            gpu_check_cuda(cudaSetDevice(0),"prefix restore primary");
            return;
        }
        output=CT::allocate_single_device(65536,evalmod_output_q,2,0);
        auto uploaded=transfer->fork_to_peer(input,primary_stream,peer_stream);
        account_transfer(input);
        CT remote_out;
        {
            gpu_check_cuda(cudaSetDevice(1),"peer EvalMod device");
            poseidon::gpu::ScopedGpuExecutionStream scoped_peer(peer_stream);
            eval->eval_mod_high_precision(uploaded,full_profile?full_profile->bootstrap_data:evalmod_data,
                full_profile?*full_profile->relin_keys:evalmod_keys,evalmod_workspace,remote_out);
        }
        transfer->record_return_from_peer(remote_out,output,peer_stream);
        account_transfer(remote_out);
        returning_source=std::move(remote_out);
        gpu_check_cuda(cudaSetDevice(0),"primary real EvalMod device");
        real();
        transfer->wait_return_on_primary(primary_stream);
        returning_source=CT{};
        gpu_check_cuda(cudaSetDevice(0),"EvalMod restore primary");
    }

    void begin_prefix(const CT &input) {
        if(!replicated_prefix || prefix_pending || input.meta.q_count!=6)
            throw std::logic_error("invalid parallel Boot prefix state");
        gpu_check_cuda(cudaSetDevice(0),"begin_prefix primary");
        const cudaStream_t primary_stream = gpu_execution_stream();
        prefix_output=CT::allocate_single_device(65536,evalmod_output_q,2,0);
        auto uploaded=transfer->fork_to_peer(input,primary_stream,peer_stream);
        account_transfer(input);
        CT remote_out;
        {
            gpu_check_cuda(cudaSetDevice(1),"peer prefix device");
            poseidon::gpu::ScopedGpuExecutionStream scoped_peer(peer_stream);
            const auto &boot=full_profile->bootstrap_data;
            auto &work=evalmod_workspace;
            if(!boot.slot_to_coeff_first || boot.post_raise_integer_multiplier>1 || !boot.post_raise_plaintext.empty())
                throw std::logic_error("unsupported replicated prefix profile");
            CT stc,prepared,raised,unused_real,imaginary;
            eval->dft_double_hoist(uploaded,boot.slot_to_coeff_matrix_qp,
                *full_profile->galois_keys,work.slot_to_coeff_double_hoist,stc);
            if(stc.meta.parms_id!=boot.q0_parms_id)throw std::logic_error("prefix S2C level mismatch");
            const double multiplier=std::round(boot.q0_over_message_ratio/stc.meta.scale);
            if(!std::isfinite(multiplier) || multiplier<1 || multiplier>std::ldexp(1.0,53))
                throw std::logic_error("prefix scale multiplier is invalid");
            eval->multiply_scalar(stc,static_cast<std::uint64_t>(multiplier),prepared);
            prepared.meta.scale=stc.meta.scale*multiplier;
            eval->bootstrap_raise(prepared,boot,work,raised);
            eval->coeff_to_slot_double_hoist(raised,boot.coeff_to_slot_matrix_qp,
                boot.minus_i_plaintext,*full_profile->galois_keys,work.coeff_to_slot_double_hoist,
                unused_real,imaginary);
            eval->eval_mod_high_precision(imaginary,boot,*full_profile->relin_keys,work,remote_out);
        }
        transfer->record_return_from_peer(remote_out,prefix_output,peer_stream);
        account_transfer(remote_out);
        returning_source=std::move(remote_out);
        prefix_pending=true;
        gpu_check_cuda(cudaSetDevice(0),"begin_prefix restore primary");
    }

    template<class PeerFn, class PrimaryFn>
    CT parallel_conv(const CT &input, std::size_t out_q, PeerFn &&peer_fn, PrimaryFn &&primary_fn) {
        gpu_check_cuda(cudaSetDevice(0),"parallel_conv primary");
        const cudaStream_t primary_stream = gpu_execution_stream();
        CT returned=CT::allocate_single_device(65536,out_q,2,0);
        auto uploaded=transfer->fork_to_peer(input,primary_stream,peer_stream);
        account_transfer(input);
        CT remote_out;
        {
            gpu_check_cuda(cudaSetDevice(1),"peer conv device");
            poseidon::gpu::ScopedGpuExecutionStream scoped_peer(peer_stream);
            remote_out=peer_fn(std::move(uploaded));
        }
        transfer->record_return_from_peer(remote_out,returned,peer_stream);
        account_transfer(remote_out);
        returning_source=std::move(remote_out);
        gpu_check_cuda(cudaSetDevice(0),"local partial device");
        primary_fn();
        transfer->wait_return_on_primary(primary_stream);
        returning_source=CT{};
        gpu_check_cuda(cudaSetDevice(0),"partial merge device");
        return returned;
    }

    void prepare_linear(const BaselineSession &s,const ManualSchedule &schedule,
        const GpuBootstrapData &boot,const GpuResNet20ManualOptions &options) {
        full_profile=s.manual_boot_profile(options,1);
        for(auto &level:full_profile->level_parameters)parameters->adopt_level(std::move(level));
        full_profile->level_parameters.clear();
        evalmod_workspace.coeff_to_slot_double_hoist.baby_tile_size=8;
        for(bool cts:{false,true}) {
            const auto &primary=cts?boot.coeff_to_slot_matrix_qp:boot.slot_to_coeff_matrix_qp;
            const auto &remote=cts?full_profile->bootstrap_data.coeff_to_slot_matrix_qp:full_profile->bootstrap_data.slot_to_coeff_matrix_qp;
            for(std::size_t i=0;i<primary.data().size();++i) {
                const auto &matrix=primary.data()[i];
                const auto q=matrix.level+1;
                if(std::find(schedule.linear_levels.begin(),schedule.linear_levels.end(),q)==schedule.linear_levels.end())continue;
                const auto groups=matrix.plan.giant_steps.size(),cut=groups/2;
                if(!cut || remote.data().at(i).level!=matrix.level || remote.data()[i].scale!=matrix.scale)
                    throw std::logic_error("peer Boot matrix differs from primary");
                gpu_check_cuda(cudaSetDevice(0),"primary linear view");
                auto left=GpuUploader::upload_double_hoist_group_range(matrix,0,cut,0);
                gpu_check_cuda(cudaSetDevice(1),"peer linear view");
                auto right=GpuUploader::upload_double_hoist_group_range(remote.data()[i],cut,groups,1);
                linear_views.emplace(q,std::make_pair(std::move(left),std::move(right)));
                std::cout<<"MANUAL_LINEAR_PREPARED q="<<q<<" groups="<<groups<<" cut="<<cut
                    <<" stage="<<(cts?"C2S":"S2C")<<" merge_before_rescale=true"<<std::endl;
            }
        }
        if(linear_views.size()!=schedule.linear_levels.size())throw std::logic_error("missing peer linear level");
    }

    bool parallel_linear(const CT &input,const GpuMatrixPlainQP &matrix,
        const std::function<void(const GpuMatrixPlainQP &,CT &)> &primary,CT &output,
        const GpuEvaluator &primary_eval) {
        auto found=linear_views.find(input.meta.q_count);
        if(found==linear_views.end())return false;
        auto &views=found->second;
        if(matrix.level+1!=input.meta.q_count)throw std::logic_error("parallel linear input Q differs from plan");
        gpu_check_cuda(cudaSetDevice(0),"parallel_linear primary");
        const cudaStream_t primary_stream = gpu_execution_stream();
        CT right=CT::allocate_single_device(65536,input.meta.q_count,2,0);
        auto uploaded=transfer->fork_to_peer(input,primary_stream,peer_stream);
        account_transfer(input);
        CT remote_out;
        {
            gpu_check_cuda(cudaSetDevice(1),"peer linear device");
            poseidon::gpu::ScopedGpuExecutionStream scoped_peer(peer_stream);
            eval->multiply_by_diag_matrix_bsgs_double_hoist(uploaded,views.second,
                *full_profile->galois_keys,0,evalmod_workspace.coeff_to_slot_double_hoist,remote_out);
        }
        transfer->record_return_from_peer(remote_out,right,peer_stream);
        account_transfer(remote_out);
        returning_source=std::move(remote_out);
        gpu_check_cuda(cudaSetDevice(0),"primary linear device");
        CT left;primary(views.first,left);
        transfer->wait_return_on_primary(primary_stream);
        primary_eval.add(left,right,output);
        returning_source=CT{};
        gpu_check_cuda(cudaSetDevice(0),"linear restore primary");
        return true;
    }
};

} // namespace network_probe
