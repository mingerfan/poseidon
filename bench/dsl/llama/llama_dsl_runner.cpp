// Genuine ckks-runtime V8 DSL runner for LLaMA-3.1-8B.
// Verifies every RuntimePlan through fhegpu::PlanVerifier and executes it via
// fhegpu::SequentialRuntime<LlamaDslApi>, reusing the fast 3.67s warm cache
// (source_cache.hpp), per-level special-P (LLAMA_FAST_P), BF16 GPU linear
// engine, and layer checkpoints. Supports `--plans p1 [p2 ...]` so multiple
// DSL plans iterate back-to-back with ZERO repeated setup!
#include "dsl_nonlinear.hpp"
#include "source_fast_boot.hpp"
#include "source_fast_linear.hpp"
#include "source_linear.hpp"
#include "source_attention.hpp"
#include "source_checkpoint.hpp"
#include "source_accuracy.hpp"
#include "llama_manual/benchmark_io.hpp"
#include "runtime/operator_spec_reader.hpp"
#include "runtime/plan_reader.hpp"
#include "runtime/runtime.hpp"
#include <rmm/mr/device/pool_memory_resource.hpp>
#include <rmm/mr/device/statistics_resource_adaptor.hpp>
#include <rmm/mr/device/per_device_resource.hpp>
#include <nlohmann/json.hpp>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using CT = poseidon::gpu::GpuCiphertextData;
using PT = poseidon::gpu::GpuPlaintextData;

double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

Json read_json_file(const std::filesystem::path &p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("cannot open JSON: " + p.string());
    return Json::parse(f);
}

// Pure-SSA Value type for fhegpu::SequentialRuntime<LlamaDslApi>:
// Ciphertext | Plaintext | Buffer (vector of CTs for pure-SSA multi-output ApiCalls!)
// Extracted tiles hold an aliasing std::shared_ptr<const CT> keeping the parent Buffer
// alive with ZERO GPU copies AND preserving exact device pointer identity for FastLinear baby reuse!
struct LlamaDslValue {
    using BufVec = std::shared_ptr<const std::vector<CT>>;
    std::variant<std::monostate, std::shared_ptr<const PT>, std::shared_ptr<const CT>, BufVec> storage;
    BufVec parent_buf;      // non-null when extracted from a Buffer
    std::size_t parent_idx = 0;

    static LlamaDslValue from_ct(CT ct) {
        LlamaDslValue v;
        v.storage = std::make_shared<const CT>(std::move(ct));
        return v;
    }
    static LlamaDslValue from_ct_alias(const BufVec &buf, std::size_t idx) {
        LlamaDslValue v;
        v.storage = std::shared_ptr<const CT>(buf, &buf->at(idx));
        v.parent_buf = buf;
        v.parent_idx = idx;
        return v;
    }
    static LlamaDslValue from_pt(PT pt) {
        LlamaDslValue v;
        v.storage = std::make_shared<const PT>(std::move(pt));
        return v;
    }
    static LlamaDslValue from_buf(std::vector<CT> vec) {
        LlamaDslValue v;
        v.storage = std::make_shared<const std::vector<CT>>(std::move(vec));
        return v;
    }
    const CT &ct() const { return *std::get<std::shared_ptr<const CT>>(storage); }
    const PT &pt() const { return *std::get<std::shared_ptr<const PT>>(storage); }
    const BufVec &buf_ptr() const { return std::get<BufVec>(storage); }
    const std::vector<CT> &buf() const { return *std::get<BufVec>(storage); }
    fhegpu::ValueKind kind() const {
        if (std::holds_alternative<std::shared_ptr<const PT>>(storage)) return fhegpu::ValueKind::Plaintext;
        if (std::holds_alternative<std::shared_ptr<const CT>>(storage)) return fhegpu::ValueKind::Ciphertext;
        if (std::holds_alternative<BufVec>(storage)) return fhegpu::ValueKind::Buffer;
        throw std::runtime_error("empty LlamaDslValue");
    }
};

struct CallSpec {
    std::string callee;
    Json meta;
    std::unique_ptr<llama_dsl::ChebNode> cheb_tree;
};

class LlamaDslApi {
public:
    using Value = LlamaDslValue;
    struct CommHandle {
        std::vector<std::optional<Value>> outputs;
    };

    LlamaDslApi(cerium_source::Runtime &rt,
                cerium_source::Api &primary_api,
                cerium_source::Api &silu_api,
                cerium_source::NativeLinearAdapter &linear,
                const std::vector<llama_manual::LayerWeightsBf16Shard> &host_weights,
                rmm::mr::statistics_resource_adaptor<rmm::mr::device_memory_resource> &mem_stats,
                bool stage_timing)
        : rt_(rt), primary_(primary_api), silu_(silu_api), linear_(linear),
          host_weights_(host_weights), mem_stats_(mem_stats), stage_timing_(stage_timing) {
        if (stage_timing_) {
            poseidon::gpu::gpu_check_cuda(cudaEventCreate(&ev0_), "dsl ev0");
            poseidon::gpu::gpu_check_cuda(cudaEventCreate(&ev1_), "dsl ev1");
        }
    }
    ~LlamaDslApi() {
        if (ev0_) cudaEventDestroy(ev0_);
        if (ev1_) cudaEventDestroy(ev1_);
    }

    void set_diag_ref_dir(const std::string &dir, std::size_t valid_tokens) {
        diag_ref_dir_ = dir;
        diag_valid_tokens_ = valid_tokens;
    }
    void bind_manifest(const Json &manifest) {
        calls_.clear();
        callee_ms_.clear();
        callee_counts_.clear();
        per_layer_s_.clear();
        add_cc_count_ = 0;
        diag_tiles_.clear();
        run_t0_ = Clock::now();
        last_layer_t_ = run_t0_;
        last_pb_ = primary_.boot_calls;
        last_sb_ = silu_.boot_calls;
        for (const auto &c : manifest.at("calls")) {
            CallSpec sp;
            sp.callee = c.at("callee").get<std::string>();
            sp.meta = c;
            if (c.contains("cheb_tree") && c.at("cheb_tree").is_object() && !c.at("cheb_tree").empty()) {
                sp.cheb_tree = llama_dsl::parse_cheb_tree(c.at("cheb_tree"));
            }
            calls_.emplace(c.at("call_id").get<std::uint64_t>(), std::move(sp));
        }
    }
    void release_active_weights() {
        if (active_gpu_shard_) drain();
        active_gpu_shard_.reset();
        active_gpu_layer_ = static_cast<std::size_t>(-1);
    }
    const std::vector<double> &per_layer_s() const { return per_layer_s_; }

    std::string name() const { return "llama-dsl-gpu-api"; }

    void preflight(std::string_view, bool, const fhegpu::TargetConfig &,
                   const fhegpu::OperatorSpec &, const fhegpu::PlanRequirements &) {}

    Value encode_plaintext(const fhegpu::ValueDesc &desc, const std::vector<double> &slots) {
        poseidon::Plaintext host;
        const auto id = rt_.parameters.get_level_by_q_count(static_cast<std::size_t>(desc.level + 1)).parms_id;
        rt_.encoder.encode(slots, id, std::exp2(desc.scale_log2), host);
        return Value::from_pt(poseidon::gpu::GpuUploader::upload_plaintext(host, rt_.device_id));
    }

    CommHandle communicate_async(const fhegpu::CommAction &,
                                 const std::vector<Value> &local_inputs,
                                 const std::vector<fhegpu::ValueDesc> &) {
        CommHandle h;
        h.outputs.reserve(local_inputs.size());
        for (const auto &v : local_inputs) h.outputs.emplace_back(v);
        return h;
    }

    std::vector<std::optional<Value>> wait(CommHandle &h) { return std::move(h.outputs); }
    void collect_completed() {}
    void drain() {
        poseidon::gpu::gpu_check_cuda(cudaStreamSynchronize(poseidon::gpu::gpu_execution_stream()), "dsl drain");
    }
    void synchronize(Value &) { drain(); }
    void validate_value(const Value &v, const fhegpu::ValueDesc &expected) const {
        if (v.kind() != expected.kind)
            throw std::runtime_error("LlamaDslApi value kind mismatch");
    }
    [[noreturn]] void abort_all(int, const std::string &reason) {
        throw std::runtime_error("LlamaDslApi aborted: " + reason);
    }

    Value compute(const fhegpu::ComputeOp &op, const std::vector<Value> &inputs) {
        using fhegpu::ComputeKind;
        switch (op.kind) {
        case ComputeKind::AddCC: {
            auto out = primary_.add(inputs[0].ct(), inputs[1].ct());
            if (!diag_ref_dir_.empty()) {
                const std::size_t idx_in_layer = add_cc_count_ % 32;
                const std::size_t layer_idx = add_cc_count_ / 32;
                if (idx_in_layer == 16) {
                    const auto t0v = rt_.decrypt_final(out);
                    double vm = 0.0, pm = 0.0;
                    for (std::size_t tok = 0; tok < 128; ++tok) {
                        for (std::size_t f = 0; f < 256; ++f) {
                            const double a = std::abs(t0v[tok * 256 + f].real());
                            if (tok < diag_valid_tokens_) { if (a > vm) vm = a; }
                            else { if (a > pm) pm = a; }
                        }
                    }
                    std::cout << "LLAMA_DSL_WATCH layer=" << layer_idx << " tile0_valid_max=" << vm
                              << " tile0_pad_max=" << pm << std::endl;
                    if (!std::isfinite(vm) || vm > 1e6 || !std::isfinite(pm) || pm > 1e6) {
                        throw std::runtime_error("OVERFLOW_DETECTED_AT_LAYER_" + std::to_string(layer_idx));
                    }
                }
                if (idx_in_layer >= 16) {
                    const std::size_t blk = layer_idx + 1;
                    if (blk == 1 || blk == 4 || blk == 8 || blk == 16 || blk == 24 || blk == 32) {
                        if (idx_in_layer == 16) diag_tiles_.assign(16, {});
                        diag_tiles_[idx_in_layer - 16] = rt_.decrypt_final(out);
                        if (idx_in_layer == 31) check_diag_block(blk);
                    }
                }
            }
            ++add_cc_count_;
            return Value::from_ct(std::move(out));
        }
        case ComputeKind::SubCC:
            return Value::from_ct(primary_.sub(inputs[0].ct(), inputs[1].ct()));
        case ComputeKind::AddCP: {
            CT out;
            primary_.eval().add_plain(inputs[0].ct(), inputs[1].pt(), out);
            return Value::from_ct(std::move(out));
        }
        case ComputeKind::SubCP: {
            CT out;
            primary_.eval().sub_plain(inputs[0].ct(), inputs[1].pt(), out);
            return Value::from_ct(std::move(out));
        }
        case ComputeKind::MulCC:
            return Value::from_ct(primary_.mul(inputs[0].ct(), inputs[1].ct()));
        case ComputeKind::MulCP:
            return Value::from_ct(primary_.cp_prepared(inputs[0].ct(), inputs[1].pt()));
        case ComputeKind::Negate:
            return Value::from_ct(primary_.cp(inputs[0].ct(), -1.0, 1.0));
        case ComputeKind::Rotate:
            return Value::from_ct(primary_.rotate(inputs[0].ct(), std::get<fhegpu::RotateAttrs>(op.attrs).steps));
        case ComputeKind::Rescale: {
            const auto &a = std::get<fhegpu::RescaleAttrs>(op.attrs);
            const std::size_t cur_q = inputs[0].ct().meta.q_count;
            const std::size_t tgt_q = static_cast<std::size_t>(a.target_level + 1);
            return Value::from_ct(primary_.rescale(inputs[0].ct(), static_cast<unsigned>(cur_q - tgt_q)));
        }
        case ComputeKind::ModSwitch: {
            const auto &a = std::get<fhegpu::ModSwitchAttrs>(op.attrs);
            return Value::from_ct(primary_.drop(inputs[0].ct(), static_cast<std::size_t>(a.target_level + 1)));
        }
        case ComputeKind::Relinearize:
            return Value::from_ct(primary_.relin(inputs[0].ct()));
        case ComputeKind::Boot: {
            const auto &a = std::get<fhegpu::BootAttrs>(op.attrs);
            auto &api = (a.operator_profile == "llama-r65536") ? silu_ : primary_;
            return Value::from_ct(api.source_bootstrap(inputs[0].ct(), "dsl_boot"));
        }
        case ComputeKind::ApiCall:
            return exec_apicall(std::get<fhegpu::ApiCallAttrs>(op.attrs), inputs);
        }
        throw std::runtime_error("unsupported ComputeKind");
    }

    const std::map<std::string, double> &callee_ms() const { return callee_ms_; }
    const std::map<std::string, std::uint64_t> &callee_counts() const { return callee_counts_; }

private:
    Value exec_apicall(const fhegpu::ApiCallAttrs &attrs, const std::vector<Value> &inputs) {
        const auto &spec = calls_.at(attrs.call_id);
        const std::string &callee = attrs.callee;
        if (callee == "llama.extract_tile") {
            const std::size_t idx = spec.meta.at("index").get<std::size_t>();
            // TRUE ZERO-COPY extraction via std::shared_ptr aliasing (0 GPU bytes copied, preserves exact device ptr!)
            return Value::from_ct_alias(inputs[0].buf_ptr(), idx);
        }

        const cudaStream_t stream = poseidon::gpu::gpu_execution_stream();
        if (stage_timing_) poseidon::gpu::gpu_check_cuda(cudaEventRecord(ev0_, stream), "dsl rec0");

        std::string bucket = callee;
        Value result;

        if (callee == "llama.boot_pair") {
            const std::string prof = spec.meta.at("profile").get<std::string>();
            auto &api = (prof == "llama-r65536") ? silu_ : primary_;
            auto arr = cerium_source::boot_pair(api, inputs[0].ct(), inputs[1].ct());
            std::vector<CT> vec;
            vec.reserve(2);
            vec.push_back(std::move(arr[0]));
            vec.push_back(std::move(arr[1]));
            result = Value::from_buf(std::move(vec));
        } else if (callee == "llama.rms_norm_after_boot") {
            const std::size_t layer = spec.meta.at("layer").get<std::size_t>();
            const std::string which = spec.meta.at("which").get<std::string>();
            bucket = which + "_after_boot";
            const int newton = spec.meta.at("rms_newton").get<int>();
            const int high_q = spec.meta.value("high_q_target", 0);
            const double d_t0 = spec.meta.at("divisor_t0").get<double>();
            const double d_rest = spec.meta.at("divisor_rest").get<double>();
            const std::size_t vtok = spec.meta.value("valid_tokens", static_cast<std::size_t>(128));
            std::vector<CT> ins;
            ins.reserve(inputs.size());
            for (const auto &v : inputs) ins.push_back(primary_.copy(v.ct()));
            const auto &gamma = (which == "attn_rms") ? host_weights_.at(layer).attention_norm : host_weights_.at(layer).ffn_norm;
            auto out = llama_dsl::rms_norm_after_boot_dsl(primary_, ins, gamma, layer, newton, d_t0, d_rest, high_q, vtok);
            result = Value::from_buf(std::move(out));
        } else if (callee == "llama.fast_linear_bf16") {
            const std::size_t layer = spec.meta.at("layer").get<std::size_t>();
            const std::string proj = spec.meta.at("proj").get<std::string>();
            bucket = "linear_" + proj;
            const std::size_t in_w = spec.meta.at("in_width").get<std::size_t>();
            const std::size_t out_w = spec.meta.at("out_width").get<std::size_t>();
            const bool o_perm = spec.meta.at("use_o_col_perm").get<bool>();
            const bool rope = spec.meta.at("with_rope").get<bool>();
            const bool rel = spec.meta.at("release_babies_after").get<bool>();
            if (active_gpu_layer_ != layer) {
                if (active_gpu_shard_) drain();
                active_gpu_shard_.reset();
                active_gpu_shard_ = cerium_source::FastLinearEngine::upload_bf16_layer_shard(host_weights_.at(layer), 0);
                active_gpu_layer_ = layer;
            }
            const auto &w = *active_gpu_shard_;
            const std::uint16_t *wptr = nullptr;
            if (proj == "q") wptr = w.q.data();
            else if (proj == "k") wptr = w.k.data();
            else if (proj == "v") wptr = w.v.data();
            else if (proj == "o") wptr = w.o.data();
            else if (proj == "gate") wptr = w.gate.data();
            else if (proj == "up") wptr = w.up.data();
            else if (proj == "down") wptr = w.down.data();
            else throw std::runtime_error("unknown proj: " + proj);
            // Zero-copy & exact GPU pointer identity when all inputs alias the same contiguous Buffer
            // (enables full FastLinear baby-step reuse across Q->K->V and Gate->Up!)
            bool shared_buf = !inputs.empty() && inputs[0].parent_buf != nullptr &&
                              inputs[0].parent_buf->size() == inputs.size();
            for (std::size_t i = 0; shared_buf && i < inputs.size(); ++i) {
                if (inputs[i].parent_buf != inputs[0].parent_buf || inputs[i].parent_idx != i) shared_buf = false;
            }
            std::vector<CT> out;
            if (shared_buf) {
                out = linear_.run_bf16_device(*inputs[0].parent_buf, in_w, out_w, wptr, o_perm, rope, proj);
            } else {
                std::vector<CT> ins;
                ins.reserve(inputs.size());
                for (const auto &v : inputs) ins.push_back(primary_.copy(v.ct()));
                out = linear_.run_bf16_device(ins, in_w, out_w, wptr, o_perm, rope, proj);
            }
            if (rel) linear_.release_input();
            result = Value::from_buf(std::move(out));
            if (proj == "down") {
                const auto now = Clock::now();
                const double layer_s = std::chrono::duration<double>(now - last_layer_t_).count();
                const double total_s = std::chrono::duration<double>(now - run_t0_).count();
                const auto dpb = primary_.boot_calls - last_pb_;
                const auto dsb = silu_.boot_calls - last_sb_;
                last_layer_t_ = now;
                last_pb_ = primary_.boot_calls;
                last_sb_ = silu_.boot_calls;
                per_layer_s_.push_back(layer_s);
                const auto bc = mem_stats_.get_bytes_counter();
                std::cout << "LLAMA_DSL_LAYER_DONE layer=" << layer
                          << " layer_s=" << layer_s << " total_s=" << total_s
                          << " boots=" << (dpb + dsb) << "(" << dpb << "+" << dsb << ")"
                          << " rmm_live_gb=" << (bc.value / 1e9)
                          << " rmm_peak_gb=" << (bc.peak / 1e9) << std::endl;
            }
        } else if (callee == "llama.qk_pair") {
            const bool fast_a = spec.meta.value("fast_attention", true);
            auto pair = cerium_source::qk_pair(primary_, {&inputs[0].ct(), &inputs[1].ct()}, inputs[2].ct());
            std::vector<CT> vec;
            vec.reserve(2);
            for (auto &sc : pair) vec.push_back(fast_a ? std::move(sc) : primary_.drop(sc, sc.meta.q_count - 2));
            result = Value::from_buf(std::move(vec));
        } else if (callee == "llama.softmax_pair_dsl") {
            const std::string sm_mode = spec.meta.at("softmax_mode").get<std::string>();
            const int inv_mode = spec.meta.value("inv_mode", 2);
            std::array<CT, 2> pair;
            if (sm_mode == "cerium_fast") {
                pair = cerium_source::softmax128_pair(primary_, inputs[0].ct(), inputs[1].ct(), inputs[2].ct());
            } else if (sm_mode == "g3g3f3_3boot") {
                const double mscale = spec.meta.value("max_scale", 80.0);
                const double mbias = spec.meta.value("max_bias", 0.0);
                pair = llama_dsl::softmax128_pair_g3g3f3_3boot(
                    primary_, inputs[0].ct(), inputs[1].ct(), inputs[2].ct(), mscale, mbias, inv_mode);
            } else {
                throw std::runtime_error("unknown softmax_mode: " + sm_mode);
            }
            std::vector<CT> vec;
            vec.reserve(2);
            vec.push_back(std::move(pair[0]));
            vec.push_back(std::move(pair[1]));
            result = Value::from_buf(std::move(vec));
        } else if (callee == "llama.softmax_batch_dsl") {
            const std::size_t b = spec.meta.at("batch_size").get<std::size_t>();
            const double mscale = spec.meta.value("max_scale", 80.0);
            const double mbias = spec.meta.value("max_bias", 0.0);
            const int inv_mode = spec.meta.value("inv_mode", 1);
            std::vector<CT> sc;
            sc.reserve(b);
            for (std::size_t i = 0; i < b; ++i) sc.push_back(primary_.copy(inputs[i].ct()));
            auto out = llama_dsl::softmax128_batch_g3g3f3_3boot(
                primary_, sc, inputs[b].ct(), mscale, mbias, inv_mode);
            result = Value::from_buf(std::move(out));
        } else if (callee == "llama.av_four") {
            auto grp = cerium_source::av_four(
                primary_, {&inputs[0].ct(), &inputs[1].ct(), &inputs[2].ct(), &inputs[3].ct()}, inputs[4].ct());
            std::vector<CT> vec;
            vec.reserve(4);
            for (auto &a : grp) vec.push_back(std::move(a));
            result = Value::from_buf(std::move(vec));
        } else if (callee == "llama.swiglu_pair_dsl") {
            const std::string mode = spec.meta.at("silu_mode").get<std::string>();
            std::array<CT, 2> pair;
            if (mode == "cerium_1boot") {
                pair = cerium_source::manual_silu_1boot_pair_fast(
                    silu_, inputs[0].ct(), inputs[1].ct(), inputs[2].ct(), inputs[3].ct());
            } else if (mode == "cheb_bsgs_1boot" || mode == "cheb_bsgs_0boot") {
                const double dm = spec.meta.at("domain_m").get<double>();
                const bool use_boot = (mode == "cheb_bsgs_1boot");
                const unsigned prec_d = spec.meta.value("prec_d", use_boot ? 2U : 1U);
                pair = llama_dsl::swiglu_cheb_bsgs_pair(
                    silu_, inputs[0].ct(), inputs[1].ct(), inputs[2].ct(), inputs[3].ct(),
                    dm, *spec.cheb_tree, use_boot, prec_d);
            } else {
                throw std::runtime_error("unknown silu_mode: " + mode);
            }
            std::vector<CT> vec;
            vec.reserve(2);
            vec.push_back(std::move(pair[0]));
            vec.push_back(std::move(pair[1]));
            result = Value::from_buf(std::move(vec));
        } else if (callee == "llama.swiglu_batch_dsl") {
            const std::size_t b = spec.meta.at("batch_size").get<std::size_t>();
            const std::string mode = spec.meta.at("silu_mode").get<std::string>();
            const double dm = spec.meta.at("domain_m").get<double>();
            const bool use_boot = (mode == "cheb_even_1boot");
            const unsigned prec_d = spec.meta.value("prec_d", use_boot ? 2U : 1U);
            std::vector<CT> gs, us;
            gs.reserve(b);
            us.reserve(b);
            for (std::size_t i = 0; i < b; ++i) gs.push_back(primary_.copy(inputs[i].ct()));
            for (std::size_t i = 0; i < b; ++i) us.push_back(primary_.copy(inputs[b + i].ct()));
            auto out = llama_dsl::swiglu_even_cheb_batch(
                silu_, gs, us, dm, *spec.cheb_tree, use_boot, prec_d);
            result = Value::from_buf(std::move(out));
        } else {
            throw std::runtime_error("unknown DSL ApiCall callee: " + callee);
        }

        if (stage_timing_) {
            poseidon::gpu::gpu_check_cuda(cudaEventRecord(ev1_, stream), "dsl rec1");
            poseidon::gpu::gpu_check_cuda(cudaEventSynchronize(ev1_), "dsl sync1");
            float ms = 0.0f;
            poseidon::gpu::gpu_check_cuda(cudaEventElapsedTime(&ms, ev0_, ev1_), "dsl elapsed");
            callee_ms_[bucket] += static_cast<double>(ms);
        }
        callee_counts_[bucket] += 1;
        return result;
    }

    void check_diag_block(std::size_t blk) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "hf-reference-block%02zu.bin", blk);
        const auto p = std::filesystem::path(diag_ref_dir_) / buf;
        std::ifstream fin(p, std::ios::binary);
        if (!fin) return;
        std::vector<double> ref(128 * 4096);
        fin.read(reinterpret_cast<char *>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(double)));
        double dot = 0, no = 0, nr = 0, se = 0, max_e = 0, max_r = 0;
        double dot_r = 0, no_r = 0, nr_r = 0;
        for (std::size_t t = 0; t < 16; ++t) {
            const auto &vals = diag_tiles_[t];
            for (std::size_t tok = 0; tok < diag_valid_tokens_; ++tok) {
                for (std::size_t f = 0; f < 256; ++f) {
                    const double v = vals[tok * 256 + f].real();
                    const double r = ref[tok * 4096 + t * 256 + f];
                    const double d = std::abs(v - r);
                    if (d > max_e) max_e = d;
                    if (std::abs(r) > max_r) max_r = std::abs(r);
                    se += d * d;
                    dot += v * r; no += v * v; nr += r * r;
                    if (tok > 0) { dot_r += v * r; no_r += v * v; nr_r += r * r; }
                }
            }
        }
        const double cos_all = dot / std::sqrt(no * nr + 1e-30);
        const double cos_rest = dot_r / std::sqrt(no_r * nr_r + 1e-30);
        const double rmse = std::sqrt(se / static_cast<double>(diag_valid_tokens_ * 4096));
        std::cout << "LLAMA_DSL_DIAG_BLOCK block=" << blk
                  << " cos_all=" << cos_all << " cos_rest=" << cos_rest
                  << " rmse=" << rmse << " max_e=" << max_e << " ref_max=" << max_r << std::endl;
    }

    cerium_source::Runtime &rt_;
    cerium_source::Api &primary_;
    cerium_source::Api &silu_;
    cerium_source::NativeLinearAdapter &linear_;
    const std::vector<llama_manual::LayerWeightsBf16Shard> &host_weights_;
    rmm::mr::statistics_resource_adaptor<rmm::mr::device_memory_resource> &mem_stats_;
    std::size_t active_gpu_layer_ = static_cast<std::size_t>(-1);
    std::optional<cerium_source::FastLinearEngine::GpuBf16LayerShard> active_gpu_shard_;
    bool stage_timing_ = true;
    cudaEvent_t ev0_{nullptr}, ev1_{nullptr};
    Clock::time_point run_t0_{}, last_layer_t_{};
    std::uint64_t last_pb_ = 0, last_sb_ = 0;
    std::vector<double> per_layer_s_;
    std::string diag_ref_dir_;
    std::size_t diag_valid_tokens_ = 38;
    std::size_t add_cc_count_ = 0;
    std::vector<std::vector<std::complex<double>>> diag_tiles_;
    std::unordered_map<std::uint64_t, CallSpec> calls_;
    std::map<std::string, double> callee_ms_;
    std::map<std::string, std::uint64_t> callee_counts_;
};

struct Cli {
    std::string fixture, weights, index, embeddings, reference, hf_reference, report, dump_output, diag_ref_dir;
    std::string public_cache, dev_key_cache;
    std::vector<std::string> plan_dirs;
    std::size_t layers = 1;
    std::size_t valid_tokens = 38;
    bool stage_timing = true;
};

Cli parse_cli(int argc, char **argv) {
    Cli c;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (k == "--fixture") c.fixture = next("--fixture");
        else if (k == "--weights") c.weights = next("--weights");
        else if (k == "--index") c.index = next("--index");
        else if (k == "--embeddings") c.embeddings = next("--embeddings");
        else if (k == "--reference") c.reference = next("--reference");
        else if (k == "--hf-reference") c.hf_reference = next("--hf-reference");
        else if (k == "--dump-output") c.dump_output = next("--dump-output");
        else if (k == "--diag-ref-dir") c.diag_ref_dir = next("--diag-ref-dir");
        else if (k == "--report") c.report = next("--report");
        else if (k == "--public-cache") c.public_cache = next("--public-cache");
        else if (k == "--dev-key-cache") c.dev_key_cache = next("--dev-key-cache");
        else if (k == "--plan-dir") c.plan_dirs.push_back(next("--plan-dir"));
        else if (k == "--layers") c.layers = std::stoull(next("--layers"));
        else if (k == "--valid-tokens") c.valid_tokens = std::stoull(next("--valid-tokens"));
        else if (k == "--stage-timing") c.stage_timing = (std::stoi(next("--stage-timing")) != 0);
        else throw std::invalid_argument("unknown arg: " + k);
    }
    if (c.fixture.empty() || c.weights.empty() || c.index.empty() ||
        c.embeddings.empty() || (c.reference.empty() && c.hf_reference.empty()) || c.plan_dirs.empty())
        throw std::invalid_argument("missing required arguments");
    return c;
}

} // namespace

int main(int argc, char **argv) {
    try {
        using namespace cerium_source;
        using namespace poseidon::gpu;
        std::cout << std::setprecision(10);
        const auto cli = parse_cli(argc, argv);

        // Enable all proven fast GPU flags consistently
        ::setenv("LLAMA_FAST_P", "1", 0);
        ::setenv("LLAMA_FAST_BOOT", "1", 0);
        ::setenv("LLAMA_FAST_LINEAR", "2", 0);
        ::setenv("LLAMA_LINEAR_KEEP_WORKSPACE", "1", 0);
        ::setenv("LLAMA_FAST_ATTENTION", "1", 0);
        ::setenv("LLAMA_FAST_SOFTMAX", "2", 0);
        ::setenv("LLAMA_FAST_RMS", "1", 0);
        ::setenv("LLAMA_FAST_NONLINEAR", "1", 0);
        ::setenv("LLAMA_FUSED_RELIN_RS2", "1", 0);
        ::setenv("LLAMA_SCALAR_CACHE", "1", 0);
        ::setenv("LLAMA_ADD_PREFIX", "1", 0);
        ::setenv("POSEIDON_NTT_ALGO", "fourstep", 1);
        ::setenv("POSEIDON_GPU_SKIP_MONTGOMERY_TABLES", "1", 0);
        ::setenv("POSEIDON_GPU_SSE_LOW_P", "2", 1);
        ::setenv("POSEIDON_RESCALE_X2", "1", 1);
        ::setenv("POSEIDON_MANUAL_BOOT_RANGE_EXPERIMENT", "1", 1);

        gpu_check_cuda(cudaSetDevice(0), "dsl setDevice");
        auto *old_mr = rmm::mr::get_current_device_resource();
        rmm::mr::pool_memory_resource<rmm::mr::device_memory_resource> pool(old_mr, 64ULL << 20, 72ULL << 30);
        rmm::mr::statistics_resource_adaptor<rmm::mr::device_memory_resource> memory(&pool);
        rmm::mr::set_per_device_resource(rmm::cuda_device_id{0}, &memory);
        ScopedGpuMemoryResource sc_mem(&memory);

        // 1. Setup ONCE (3.7s warm cache!)
        const auto t_setup0 = Clock::now();
        const auto literal = parameters_from_fixture(cli.fixture.c_str());
        require_cerium_parameters(literal);
        const auto rots = source_rotations();
        HostRuntimeKeys hk = HostRuntimeKeys::create(literal, rots, cli.dev_key_cache);
        poseidon::KeyGenerator setup_kg(hk.context, hk.secret_key);
        poseidon::CKKSEncoder setup_enc(hk.context);
        auto bundle = fast_boot::prepare_host_fast_boot_bundle(
            hk.context, setup_kg, setup_enc, rots, cli.public_cache, cli.dev_key_cache);
        Runtime rt(hk, 0, true);
        fast_boot::install_fast_runtime_levels_from_bundle(rt, bundle);
        manual_backend::SubmissionOwner owner;
        auto pair = fast_boot::make_fast_profile_pair(rt, owner, &bundle, cli.public_cache);
        manual_backend::BoundApi primary(rt, owner, std::move(pair[0]), 2ULL << 30);
        manual_backend::BoundApi silu(rt, owner, std::move(pair[1]), 512ULL << 20);
        NativeLinearAdapter linear(primary.get(), rt.context);
        const double setup_s = elapsed_s(t_setup0);

        // 2. Load BF16 layer weights into host RAM ONCE (streamed 1 layer = 436MB at a time to GPU!)
        const auto t_w0 = Clock::now();
        llama_manual::SafetensorWeights w_reader(cli.weights, cli.index);
        w_reader.validate_model_index(cli.layers);
        std::vector<llama_manual::LayerWeightsBf16Shard> host_weights;
        host_weights.reserve(cli.layers);
        for (std::size_t l = 0; l < cli.layers; ++l) {
            host_weights.push_back(w_reader.load_layer_bf16_shard(l, 0, 1));
        }
        const double weight_s = elapsed_s(t_w0);

        // 3. Encrypt embeddings + causal mask ONCE
        const auto embeddings = llama_manual::benchmark::read_tensor(cli.embeddings, "embeddings", 0);
        std::vector<double> reference;
        if (!cli.reference.empty()) {
            reference = llama_manual::benchmark::read_tensor(cli.reference, "hidden", cli.layers);
        }
        std::vector<double> hf_ref;
        if (!cli.hf_reference.empty()) {
            std::ifstream hf_in(cli.hf_reference, std::ios::binary);
            if (!hf_in) throw std::runtime_error("cannot open hf-reference: " + cli.hf_reference);
            hf_ref.resize(128 * 4096);
            hf_in.read(reinterpret_cast<char *>(hf_ref.data()), static_cast<std::streamsize>(hf_ref.size() * sizeof(double)));
        }
        std::vector<CT> init_tiles;
        init_tiles.reserve(16);
        for (std::size_t t = 0; t < 16; ++t) init_tiles.push_back(rt.encrypt(layout::pack_tile(embeddings, 4096, t), 6));
        CT mask_ct = rt.encrypt(layout::causal_mask(cli.valid_tokens), 27);
        gpu_check_cuda(cudaDeviceSynchronize(), "dsl inputs ready");

        std::cout << "LLAMA_DSL_SETUP_READY setup_s=" << setup_s << " weight_load_s=" << weight_s
                  << " plans=" << cli.plan_dirs.size() << std::endl;

        LlamaDslApi dsl_api(rt, primary.get(), silu.get(), linear, host_weights, memory, cli.stage_timing);
        if (!cli.diag_ref_dir.empty()) dsl_api.set_diag_ref_dir(cli.diag_ref_dir, cli.valid_tokens);
        fhegpu::SequentialRuntime<LlamaDslApi> runtime(0, 1, 1, dsl_api);

        Json all_reports = Json::array();
        for (const auto &pdir_str : cli.plan_dirs) {
            try {
            const std::filesystem::path pdir(pdir_str);
            const auto spec = fhegpu::OperatorSpecReader::read_file((pdir / "operator-spec.json").string());
            const auto loaded_plan = fhegpu::RuntimePlanReader::read_file((pdir / "model.runtime-plan.json").string());
            const auto manifest = read_json_file(pdir / "llama-manifest.json");
            dsl_api.bind_manifest(manifest);

            // Bind external Device inputs (16 state tiles + 1 causal mask)
            std::unordered_map<fhegpu::ValueId, LlamaDslValue> inputs;
            if (loaded_plan.plan.external_inputs.size() != 17)
                throw std::runtime_error("expected 17 external inputs (16 tiles + 1 mask)");
            for (std::size_t t = 0; t < 16; ++t) {
                inputs.emplace(loaded_plan.plan.external_inputs[t], LlamaDslValue::from_ct(primary.get().copy(init_tiles[t])));
            }
            inputs.emplace(loaded_plan.plan.external_inputs[16], LlamaDslValue::from_ct(primary.get().copy(mask_ct)));

            const auto pb0 = primary.get().boot_calls;
            const auto sb0 = silu.get().boot_calls;
            fhegpu::RuntimeResources res{spec, std::nullopt, true, {}};

            const auto t_run0 = Clock::now();
            auto artifact = runtime.run(loaded_plan, res, inputs);
            const double run_wall_s = elapsed_s(t_run0);
            const auto pb = primary.get().boot_calls - pb0;
            const auto sb = silu.get().boot_calls - sb0;

            // Decrypt & measure accuracy vs Cerium reference AND optional TRUE HF PyTorch reference
            ComplexReferenceMetric metric, hf_metric;
            double dot_hf = 0.0, norm_out = 0.0, norm_hf = 0.0;
            std::vector<double> decrypted_out;
            if (!cli.dump_output.empty()) decrypted_out.assign(128 * 4096, 0.0);
            for (std::size_t t = 0; t < 16; ++t) {
                const auto vid = loaded_plan.plan.final_outputs.at(t);
                const auto vals = rt.decrypt_final(artifact.values.at(vid).value.ct());
                for (std::size_t tok = 0; tok < 128; ++tok) {
                    for (std::size_t f = 0; f < 256; ++f) {
                        const auto z = vals[tok * 256 + f];
                        if (!decrypted_out.empty()) decrypted_out[tok * 4096 + t * 256 + f] = z.real();
                        const bool valid = tok < cli.valid_tokens;
                        if (!reference.empty()) {
                            metric.observe(z, reference[tok * 4096 + t * 256 + f], valid);
                        }
                        if (!hf_ref.empty()) {
                            const double hr = hf_ref[tok * 4096 + t * 256 + f];
                            hf_metric.observe(z, hr, valid);
                            if (valid) {
                                dot_hf += z.real() * hr;
                                norm_out += z.real() * z.real();
                                norm_hf += hr * hr;
                            }
                        }
                    }
                }
            }
            if (!decrypted_out.empty()) {
                std::ofstream dout(cli.dump_output, std::ios::binary);
                dout.write(reinterpret_cast<const char *>(decrypted_out.data()),
                           static_cast<std::streamsize>(decrypted_out.size() * sizeof(double)));
            }
            dsl_api.release_active_weights();
            const auto acc = reference.empty() ? ComplexReferenceSummary{} : metric.finish();
            const auto hf_acc = hf_ref.empty() ? ComplexReferenceSummary{} : hf_metric.finish();
            const double hf_cos = (!hf_ref.empty() && norm_out > 0 && norm_hf > 0)
                ? (dot_hf / std::sqrt(norm_out * norm_hf)) : 0.0;

            Json entry = {
                {"plan_id", loaded_plan.plan.plan_id},
                {"plan_dir", pdir_str},
                {"format_version", loaded_plan.plan.format_version},
                {"preset", manifest.value("preset", "")},
                {"verifier_passed", true},
                {"setup_seconds", setup_s},
                {"weight_load_seconds", weight_s},
                {"online_execution_seconds", artifact.timing.online_execution_nanoseconds / 1e9},
                {"runtime_wall_seconds", run_wall_s},
                {"primary_boots", pb},
                {"silu_boots", sb},
                {"total_boots", pb + sb},
                {"vs_cerium_max_err", acc.maximum_complex_error},
                {"vs_cerium_rmse", acc.rmse},
                {"vs_cerium_pass_1e3", reference.empty() ? false : acc.passed()},
                {"vs_hf_max_err", hf_acc.maximum_complex_error},
                {"vs_hf_rmse", hf_acc.rmse},
                {"vs_hf_cosine", hf_cos},
                {"rmm_peak_bytes", memory.get_bytes_counter().peak},
                {"per_layer_seconds", dsl_api.per_layer_s()},
                {"stage_gpu_ms", dsl_api.callee_ms()},
                {"stage_counts", dsl_api.callee_counts()},
            };
            all_reports.push_back(entry);
            std::cout << "LLAMA_DSL_RUN preset=" << manifest.value("preset", "")
                      << " online_s=" << (artifact.timing.online_execution_nanoseconds / 1e9)
                      << " boots=" << (pb + sb) << "(" << pb << "+" << sb << ")"
                      << " vs_cerium_err=" << acc.maximum_complex_error << " (rmse=" << acc.rmse << ")"
                      << " vs_hf_err=" << hf_acc.maximum_complex_error << " (rmse=" << hf_acc.rmse
                      << ", cos=" << hf_cos << ")" << std::endl;
            } catch (const std::exception &ex) {
                std::cerr << "LLAMA_DSL_PLAN_ERROR plan_dir=" << pdir_str << " err=" << ex.what() << std::endl;
                all_reports.push_back({{"plan_dir", pdir_str}, {"preset", pdir_str}, {"error", ex.what()}});
            }
        }

        if (!cli.report.empty()) {
            std::ofstream out(cli.report);
            out << all_reports.dump(2) << "\n";
        }
        (void)cudaDeviceSynchronize();
        rmm::mr::set_per_device_resource(rmm::cuda_device_id{0}, old_mr);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "LLAMA_DSL_FAILED: " << e.what() << "\n";
        return 1;
    }
}
