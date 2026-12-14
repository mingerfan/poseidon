#include "poseidon/ckks_encoder.h"
#include "poseidon/decryptor.h"
#include "poseidon/encryptor.h"
#include "poseidon/keygenerator.h"
#include "poseidon/runtime_api/poseidon_gpu_api.h"
#include "poseidon/runtime_api/s2c_bootstrap.h"
#include "runtime/operator_spec_reader.hpp"
#include "runtime/plan_reader.hpp"
#include "runtime/runtime.hpp"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using poseidon::runtime_api::PoseidonGpuApi;
using poseidon::runtime_api::PoseidonGpuValue;
using Values = std::unordered_map<fhegpu::ValueId, PoseidonGpuValue>;
using Descriptors = std::unordered_map<fhegpu::ValueId, const fhegpu::ValueDesc *>;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Json read_json(const char *path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error(std::string("Cannot open ") + path);
    return Json::parse(stream);
}

void write_json(const char *path, const Json &data) {
    std::ofstream stream(path);
    stream << data.dump() << '\n';
    if (!stream) throw std::runtime_error(std::string("Cannot write ") + path);
}

fhegpu::PrepareBackend prepare_backend(std::string_view backend) {
    if (backend == "cpu") return fhegpu::PrepareBackend::Cpu;
    if (backend == "gpu") return fhegpu::PrepareBackend::Gpu;
    if (backend == "auto") return fhegpu::PrepareBackend::Auto;
    throw std::runtime_error("--backend must be cpu, gpu or auto");
}

struct FusedEncodes {
    std::unordered_map<std::size_t, fhegpu::ValueId> fused_dest;
    std::unordered_set<std::size_t> skip_ordinals;
};

FusedEncodes find_gpu_fused_encodes(const fhegpu::RuntimePlan &plan) {
    Descriptors desc;
    for (const auto &d : plan.values) desc.emplace(d.id, &d);
    // Exactly three references to the host value: definition, transfer, release.
    std::unordered_map<fhegpu::ValueId, std::size_t> refs, releases;
    std::unordered_map<fhegpu::ValueId, const fhegpu::Instruction *> transfers;
    for (const auto *phase : {&plan.initialization, &plan.execution, &plan.finalization}) {
        for (const auto &ins : *phase) {
            if (const auto *enc = std::get_if<fhegpu::EncodeOp>(&ins.body)) {
                ++refs[enc->output];
            } else if (const auto *prep = std::get_if<fhegpu::PreparePlaintextOp>(&ins.body)) {
                ++refs[prep->output];
            } else if (const auto *op = std::get_if<fhegpu::ComputeOp>(&ins.body)) {
                for (auto id : op->inputs) ++refs[id];
                ++refs[op->output];
            } else if (const auto *comm = std::get_if<fhegpu::CommAction>(&ins.body)) {
                for (auto id : comm->inputs) ++refs[id];
                for (auto id : comm->outputs) ++refs[id];
                if (phase == &plan.initialization && comm->kind == fhegpu::CommKind::Transfer &&
                    comm->inputs.size() == 1 && comm->outputs.size() == 1)
                    transfers.emplace(comm->inputs.front(), &ins);
            } else if (const auto *release = std::get_if<fhegpu::ReleaseOp>(&ins.body)) {
                ++refs[release->value];
                if (phase == &plan.initialization) releases.emplace(release->value, ins.ordinal);
            }
        }
    }
    for (auto id : plan.final_outputs) ++refs[id];
    FusedEncodes result;
    for (const auto &ins : plan.initialization) {
        const auto *enc = std::get_if<fhegpu::EncodeOp>(&ins.body);
        if (!enc) continue;
        const auto id = enc->output;
        const auto &host = *desc.at(id);
        if (host.place.kind != fhegpu::PlaceKind::Host || host.kind != fhegpu::ValueKind::Plaintext ||
            refs[id] != 3 || !transfers.contains(id) || !releases.contains(id)) continue;
        const auto &transfer = *transfers.at(id);
        const auto dev_id = std::get<fhegpu::CommAction>(transfer.body).outputs.front();
        const auto &dev = *desc.at(dev_id);
        if (dev.place.kind != fhegpu::PlaceKind::Device || dev.kind != fhegpu::ValueKind::Plaintext ||
            !dev.ntt || dev.components != 1 || ins.ordinal >= transfer.ordinal ||
            transfer.ordinal >= releases.at(id)) continue;
        result.fused_dest.emplace(ins.ordinal, dev_id);
        result.skip_ordinals.insert(transfer.ordinal);
        result.skip_ordinals.insert(releases.at(id));
    }
    return result;
}

void check_encode_backend(const fhegpu::RuntimePlan &plan, fhegpu::PrepareBackend backend, bool allow_fused_gpu) {
    if (backend == fhegpu::PrepareBackend::Auto) return;
    const auto fused = allow_fused_gpu && backend == fhegpu::PrepareBackend::Gpu
        ? find_gpu_fused_encodes(plan) : FusedEncodes{};
    const auto place = backend == fhegpu::PrepareBackend::Cpu ? fhegpu::PlaceKind::Host : fhegpu::PlaceKind::Device;
    std::unordered_map<fhegpu::ValueId, fhegpu::PlaceKind> places;
    for (const auto &value : plan.values) places.emplace(value.id, value.place.kind);
    for (const auto *section : {&plan.initialization, &plan.execution, &plan.finalization}) {
        for (const auto &instruction : *section) {
            const auto *encode = std::get_if<fhegpu::EncodeOp>(&instruction.body);
            if (section == &plan.initialization && fused.fused_dest.contains(instruction.ordinal)) continue;
            if (encode && places.at(encode->output) != place)
                throw std::runtime_error("--backend differs from the compiled eager encoding placement");
        }
    }
}

fhegpu::BundleReadOptions bundle_options() {
    fhegpu::BundleReadOptions options;
    if (const char *env = std::getenv("POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES")) {
        const std::string_view text(env);
        const auto result = std::from_chars(text.data(), text.data() + text.size(),
                                            options.resident_byte_limit);
        if (result.ec != std::errc{} || result.ptr != text.end())
            throw std::runtime_error("Invalid POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES");
    }
    return options;
}

template <class Moduli>
std::vector<std::uint64_t> primes(const Moduli &moduli) {
    std::vector<std::uint64_t> result;
    for (const auto &prime : moduli) result.push_back(prime.value());
    return result;
}

Json describe_spec(const poseidon::PoseidonContext &ctx, const fhegpu::BootProfile &boot) {
    const auto &parameters = *ctx.parameters_literal();
    std::vector<int> widths;
    for (const auto &q : parameters.q()) widths.push_back(q.bit_count());
    const Json support{{"supported", true}, {"latency_us_by_level", nullptr}, {"noise_by_level", nullptr}};
    Json operators;
    for (const auto *kind : {"add_cc", "add_cp", "sub_cc", "sub_cp", "mul_cc", "mul_cp",
                            "negate", "rotate", "rescale", "mod_switch", "relinearize"})
        operators[kind] = support;
    operators["rescale"]["max_levels_per_op"] = 4;
    operators["boot"] = {{"supported", true}};
    const auto context = "poseidon-ckks-gpu-" + std::to_string(parameters.degree()) + "-q" +
                         std::to_string(widths.size()) + "-s2c";
    return {
        {"spec_format_version", 2}, {"spec_id", context + "-estimated-v1"},
        {"version", 1}, {"status", "validated"}, {"target_id", "poseidon-ckks-gpu"},
        {"rescale_mode", "lazy"}, {"noise_unit", nullptr},
        {"provenance", {{"kind", "native-context"}, {"repository", "poseidon"},
                        {"revision", "35b3053bf7146870a11183b9163d720e9763342e"},
                        {"path", "src/poseidon/runtime_api/s2c/native_boot.cpp"},
                        {"source_sha256", "sha256:" + std::string(64, '0')}}},
        {"context", {{"context_id", context}, {"poly_degree", parameters.degree()},
                     {"rns_moduli_log2", widths}, {"max_modulus_log2", *std::max_element(widths.begin(), widths.end())},
                     {"default_scale_log2", parameters.log_scale()}}},
        {"levels", {{"lower_bound", 0}, {"upper_bound", widths.size() - 1}}},
        {"operators", operators},
        {"boot_profiles", Json::array({{{"profile_id", boot.profile_id}, {"implementation", "native"},
            {"input_level_min", boot.input_level_min}, {"input_level_max", boot.input_level_max},
            {"input_components", boot.input_components}, {"output_level", boot.output_level},
            {"output_components", boot.output_components}, {"output_scale_log2", boot.output_scale_log2},
            {"latency_us_by_input_level", nullptr}, {"noise_by_input_level", nullptr},
            {"host_requirements", {{"needs_secret_key", boot.needs_secret_key},
                                   {"needs_host_compute", boot.needs_host_compute}}}}})},
    };
}

class AuditOutput {
    std::ostringstream text_;
    std::streambuf *previous_ = std::cout.rdbuf(text_.rdbuf());

public:
    AuditOutput() = default;
    AuditOutput(const AuditOutput &) = delete;
    AuditOutput &operator=(const AuditOutput &) = delete;

    ~AuditOutput() {
        std::cout.rdbuf(previous_);
        std::cout << text_.str() << std::flush;
    }

    std::string str() const { return text_.str(); }
};

void read_security_audit(Json &report, const std::string &data, std::size_t main_hw, bool require_budget) {
    report["max_eval_key_log2_pq"] = nullptr;
    report["ephemeral_secret_hw"] = nullptr;
    std::istringstream input(data);
    std::string line;
    while (std::getline(input, line)) {
        if (line.starts_with("SECRET_AUDIT")) {
            if (line.find("nonzero=PASS ternary=PASS RNS=PASS") == std::string::npos)
                throw std::runtime_error("Native secret audit fails");
            const auto h = line.find("actual_h=");
            if (h == std::string::npos) throw std::runtime_error("Native secret audit omitted its weight");
            const auto actual = std::stoul(line.substr(h + 9));
            if (line.starts_with("SECRET_AUDIT role=main ")) report["main_secret_hw"] = actual;
            if (line.starts_with("SECRET_AUDIT role=ephemeral ")) report["ephemeral_secret_hw"] = actual;
        }
        constexpr std::string_view prefix = "KEY_BUDGET max_log2_pq=";
        if (line.starts_with(prefix)) {
            report["max_eval_key_log2_pq"] = std::stod(line.substr(prefix.size()));
            report["native_global_key_fallback_absent"] = line.ends_with("global_key_fallback=absent");
        }
    }
    if (report.value("main_secret_hw", std::size_t{}) != main_hw ||
        (require_budget && (report["ephemeral_secret_hw"] != 32 || !report.value("native_global_key_fallback_absent", false)
         || report["max_eval_key_log2_pq"].is_null() || !(report["max_eval_key_log2_pq"].get<double>() < 1782))))
        throw std::runtime_error("Native Boot security audit is incomplete or outside the modulus budget");
    report["real_ternary_secret"] = "PASS";
    report["key_budget_scope"] = "native Boot evaluation keys";
    report["formal_security"] = "NOT_EVALUATED";
}

std::size_t count_native_boots(const fhegpu::RuntimePlan &plan, std::string_view profile_id) {
    std::size_t count = 0;
    for (const auto *section : {&plan.initialization, &plan.execution, &plan.finalization}) {
        for (const auto &instruction : *section) {
            const auto *compute = std::get_if<fhegpu::ComputeOp>(&instruction.body);
            if (!compute || compute->kind != fhegpu::ComputeKind::Boot) continue;
            const auto &boot = std::get<fhegpu::BootAttrs>(compute->attrs);
            if (compute->place.kind != fhegpu::PlaceKind::Device
                || boot.implementation != fhegpu::BootImplementation::Native
                || boot.operator_profile != profile_id)
                throw std::runtime_error("Every Boot must use the selected native S2C device profile");
            ++count;
        }
    }
    return count;
}

std::vector<double> fixture_values(const Json &row, fhegpu::ValueId id, std::size_t slots) {
    const auto &value_id = row.at("value_id");
    if (value_id.is_string() ? value_id.get<std::string>() != std::to_string(id)
                             : value_id.get<fhegpu::ValueId>() != id)
        throw std::runtime_error("Fixture ValueId does not match RuntimePlan");
    auto result = row.at("values").get<std::vector<double>>();
    if (result.size() > slots || !std::all_of(result.begin(), result.end(), [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("Invalid fixture values");
    return result;
}

PoseidonGpuValue transfer_value(PoseidonGpuApi &api, const fhegpu::ValueDesc &source,
                                const fhegpu::ValueDesc &destination, const PoseidonGpuValue &value) {
    fhegpu::CommAction transfer;
    transfer.kind = fhegpu::CommKind::Transfer;
    transfer.hint = fhegpu::CommHint::PointToPoint;
    transfer.inputs = {source.id};
    transfer.outputs = {destination.id};
    transfer.output_types = {fhegpu::ValueKind::Ciphertext};
    transfer.sources = {source.place};
    transfer.destinations = {destination.place};
    auto handle = api.communicate_async(transfer, {value}, {destination});
    auto values = api.wait(handle);
    if (values.size() != 1 || !values.front()) throw std::runtime_error("Unable to transfer ciphertext");
    return std::move(*values.front());
}

PoseidonGpuValue host_output(PoseidonGpuApi &api, const fhegpu::ValueDesc &source,
                             const PoseidonGpuValue &value) {
    if (source.place.kind == fhegpu::PlaceKind::Host) return value;
    auto destination = source;
    destination.place = {fhegpu::PlaceKind::Host, 0, 0};
    return transfer_value(api, source, destination, value);
}

Json timing_json(const fhegpu::RuntimeTiming &timing) {
    return {{"online_execution_ms", timing.online_execution_nanoseconds / 1e6},
            {"initialization_ms", timing.initialization_nanoseconds / 1e6},
            {"total_plan_ms", (timing.initialization_nanoseconds + timing.online_execution_nanoseconds) / 1e6},
            {"compute_submission_including_boot_ms", timing.compute_including_boot_nanoseconds / 1e6},
            {"compute_submission_excluding_boot_ms", timing.compute_excluding_boot_nanoseconds() / 1e6},
            {"boot_submission_ms", timing.boot_nanoseconds / 1e6}, {"boot_calls", timing.boot_calls},
            {"bundle_read_ms", timing.bundle_read_nanoseconds / 1e6},
            {"bundle_resident_load_ms", timing.bundle_resident_load_nanoseconds / 1e6},
            {"bundle_resident_bytes", timing.bundle_resident_bytes},
            {"encode_submission_ms", timing.encode_nanoseconds / 1e6}};
}

std::uint64_t elapsed_ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

class EagerSession {
    PoseidonGpuApi &api_;
    const fhegpu::RuntimePlan &plan_;
    const Descriptors &desc_;
    const fhegpu::PrepareBackend encode_backend_;
    Values shared_;
    std::vector<const fhegpu::Instruction *> per_sample_;
    std::optional<fhegpu::PlaintextBundleLoader> bundle_;
    fhegpu::RuntimeTiming init_;

    std::vector<double> read_slots(const fhegpu::EncodeOp &encode, fhegpu::RuntimeTiming &timing) {
        std::vector<double> raw;
        if (const auto *inlined = std::get_if<fhegpu::InlineEncodePayload>(&encode.payload)) raw = inlined->values;
        else {
            const auto start = Clock::now();
            raw = bundle_.value().read(std::get<fhegpu::BundleEncodePayload>(encode.payload).content);
            timing.bundle_read_nanoseconds += elapsed_ns(start);
        }
        for (double &v : raw) if (v == 0.0) v = 0.0;
        return raw;
    }

    void step(const fhegpu::Instruction &ins, Values &values, fhegpu::RuntimeTiming &timing, std::ostream &trace,
              const std::unordered_set<fhegpu::ValueId> *borrowed = nullptr) {
        const auto &body = ins.body;
        const auto event = [&](std::string_view name, fhegpu::ValueId id, std::string_view op, std::uint64_t ns) {
            trace << "0," << name << ',' << id << ',' << ins.ordinal << ",," << op << ',' << ns << '\n';
        };
        const auto bind = [&](fhegpu::ValueId id, PoseidonGpuValue value) {
            api_.validate_value(value, *desc_.at(id));
            if (!values.emplace(id, std::move(value)).second) throw std::runtime_error("Duplicate eager ValueId");
        };
        if (const auto *encode = std::get_if<fhegpu::EncodeOp>(&body)) {
            if (&values != &shared_) throw std::runtime_error("Unexpected per-sample plaintext encoding");
            auto raw = read_slots(*encode, timing);
            const auto start = Clock::now();
            auto value = api_.encode_plaintext(*desc_.at(encode->output), raw);
            const auto ns = elapsed_ns(start);
            ++timing.encode_calls;
            timing.encode_nanoseconds += ns;
            bind(encode->output, std::move(value));
            event("encode", encode->output, "Encode", ns);
        } else if (const auto *op = std::get_if<fhegpu::ComputeOp>(&body)) {
            std::vector<PoseidonGpuValue> inputs;
            for (const auto id : op->inputs) inputs.push_back(values.at(id));
            const auto start = Clock::now();
            auto output = [&] {
                if (!op->reuse_input) return api_.compute(*op, inputs);
                if (*op->reuse_input != 0 || shared_.contains(op->inputs.front()) || !api_.supports_reuse(*op))
                    throw std::runtime_error("Invalid reuse of an eager session value");
                values.erase(op->inputs.front());
                // A residual or sibling can still own this input after this stage.
                if (borrowed && borrowed->contains(op->inputs.front())) {
                    auto fresh = *op;
                    fresh.reuse_input.reset();
                    return api_.compute(fresh, inputs);
                }
                auto reused = std::move(inputs.front());
                inputs.erase(inputs.begin());
                return api_.compute_reuse(*op, std::move(reused), inputs);
            }();
            const auto ns = elapsed_ns(start);
            ++timing.compute_calls;
            timing.compute_including_boot_nanoseconds += ns;
            if (op->kind == fhegpu::ComputeKind::Boot) {
                ++timing.boot_calls;
                timing.boot_nanoseconds += ns;
            }
            bind(op->output, std::move(output));
            event("compute", op->output, fhegpu::to_string(op->kind), ns);
        } else if (const auto *action = std::get_if<fhegpu::CommAction>(&body)) {
            std::vector<PoseidonGpuValue> inputs;
            std::vector<fhegpu::ValueDesc> outputs;
            for (const auto id : action->inputs) inputs.push_back(values.at(id));
            for (const auto id : action->outputs) outputs.push_back(*desc_.at(id));
            const auto start = Clock::now();
            auto handle = api_.communicate_async(*action, inputs, outputs);
            auto transferred = api_.wait(handle);
            if (transferred.size() != outputs.size()) throw std::runtime_error("Unexpected transfer size");
            for (std::size_t i = 0; i < outputs.size(); ++i) {
                if (!transferred[i]) throw std::runtime_error("Missing transferred value");
                bind(outputs[i].id, std::move(*transferred[i]));
            }
            event("comm_wait", action->id, fhegpu::to_string(action->kind), elapsed_ns(start));
        } else if (const auto *release = std::get_if<fhegpu::ReleaseOp>(&body)) {
            if (values.erase(release->value) != 1) throw std::runtime_error("Release of an absent eager value");
        } else if (std::holds_alternative<fhegpu::FenceOp>(body)) {
            api_.drain();
        } else {
            throw std::runtime_error("Non-eager operation in shared initialization session");
        }
    }

public:
    EagerSession(PoseidonGpuApi &api, const fhegpu::RuntimePlan &plan, const Descriptors &descriptors,
                 fhegpu::PrepareBackend encode_backend = fhegpu::PrepareBackend::Auto)
        : api_(api), plan_(plan), desc_(descriptors), encode_backend_(encode_backend) {}

    double initialize(const std::optional<std::filesystem::path> &directory, std::size_t slots) {
        const auto start = Clock::now();
        std::vector<std::string> names;
        for (const auto &ins : plan_.initialization) {
            if (const auto *encode = std::get_if<fhegpu::EncodeOp>(&ins.body)) {
                if (const auto *payload = std::get_if<fhegpu::BundleEncodePayload>(&encode->payload))
                    names.push_back(payload->content);
            }
        }
        if (plan_.plaintext_bundle) {
            if (!directory) throw std::runtime_error("Missing bundle for eager initialization");
            bundle_ = fhegpu::PlaintextBundleLoader::open(*directory, *plan_.plaintext_bundle, names, slots, false, bundle_options());
            init_.bundle_resident_bytes = bundle_->resident_bytes();
            init_.bundle_resident_load_nanoseconds = static_cast<std::uint64_t>(bundle_->resident_load_seconds() * 1e9);
        }
        std::unordered_set<fhegpu::ValueId> sample(plan_.external_inputs.begin(), plan_.external_inputs.end());
        std::ofstream omit;
        const auto fused = encode_backend_ == fhegpu::PrepareBackend::Gpu
            ? find_gpu_fused_encodes(plan_) : FusedEncodes{};
        constexpr std::size_t kMaxInflight = 16;
        std::deque<PoseidonGpuValue> inflight;
        const auto bind = [&](fhegpu::ValueId id, PoseidonGpuValue value) {
            api_.validate_value(value, *desc_.at(id));
            if (!shared_.emplace(id, std::move(value)).second) throw std::runtime_error("Duplicate GPU plaintext");
        };
        for (const auto &ins : plan_.initialization) {
            if (fused.skip_ordinals.contains(ins.ordinal)) continue;
            if (auto it = fused.fused_dest.find(ins.ordinal); it != fused.fused_dest.end()) {
                const auto dev_id = it->second;
                auto raw = read_slots(std::get<fhegpu::EncodeOp>(ins.body), init_);
                if (raw.empty()) raw.push_back(0.0);
                const auto submitted = Clock::now();
                auto value = api_.prepare_plaintext_async(*desc_.at(dev_id), raw, fhegpu::PrepareBackend::Gpu);
                init_.encode_nanoseconds += elapsed_ns(submitted);
                ++init_.encode_calls;
                inflight.push_back(value);
                bind(dev_id, std::move(value));
                if (inflight.size() >= kMaxInflight) {
                    api_.synchronize(inflight.front());
                    inflight.pop_front();
                    api_.collect_completed();
                }
                continue;
            }
            bool dependent = false;
            if (const auto *action = std::get_if<fhegpu::CommAction>(&ins.body)) {
                dependent = std::any_of(action->inputs.begin(), action->inputs.end(), [&](auto id) { return sample.contains(id); });
                if (dependent) {
                    if (std::any_of(action->inputs.begin(), action->inputs.end(), [&](auto id) { return !sample.contains(id); }))
                        throw std::runtime_error("Mixed public and encrypted eager input transfer");
                    sample.insert(action->outputs.begin(), action->outputs.end());
                }
            } else if (const auto *release = std::get_if<fhegpu::ReleaseOp>(&ins.body)) {
                dependent = sample.contains(release->value);
            } else if (!(std::holds_alternative<fhegpu::EncodeOp>(ins.body) || std::holds_alternative<fhegpu::FenceOp>(ins.body))) {
                throw std::runtime_error("Unsupported eager initializer in shared session");
            }
            if (dependent) per_sample_.push_back(&ins);
            else step(ins, shared_, init_, omit);
            if (std::holds_alternative<fhegpu::FenceOp>(ins.body)) inflight.clear(); // step drained the API
        }
        api_.drain();
        inflight.clear();
        bundle_.reset();
        init_.initialization_nanoseconds = elapsed_ns(start);
        return init_.initialization_nanoseconds / 1e6;
    }

    fhegpu::RunArtifact<PoseidonGpuValue> run(const Values &inputs, const std::string &trace_path) {
        auto values = shared_;
        for (const auto &[id, input] : inputs) {
            api_.validate_value(input, *desc_.at(id));
            if (!values.emplace(id, input).second) throw std::runtime_error("Duplicate external ValueId");
        }
        std::ofstream trace(trace_path + ".rank0.csv");
        if (!trace) throw std::runtime_error("Cannot open sample trace");
        trace << "rank,event,id,ordinal,consumer_ordinal,op,duration_ns\n";
        fhegpu::RunArtifact<PoseidonGpuValue> result;
        const auto online = Clock::now();
        for (const auto *ins : per_sample_) step(*ins, values, result.timing, trace);
        for (const auto *phase : {&plan_.execution, &plan_.finalization})
            for (const auto &ins : *phase) step(ins, values, result.timing, trace);
        for (auto id : plan_.final_outputs) {
            auto &value = values.at(id);
            api_.synchronize(value);
            result.values.emplace(id, fhegpu::ArtifactValue<PoseidonGpuValue>{desc_.at(id)->place, std::move(value)});
        }
        api_.drain();
        result.timing.online_execution_nanoseconds = elapsed_ns(online);
        return result;
    }

    fhegpu::RunArtifact<PoseidonGpuValue> run_device(const Values &device_inputs, std::ostream &trace) {
        Values values = shared_;
        std::unordered_set<fhegpu::ValueId> borrowed, bypassed;
        const auto bind = [&](auto id, const PoseidonGpuValue &value) {
            const auto &d = *desc_.at(id);
            if (d.place.kind != fhegpu::PlaceKind::Device || d.kind != fhegpu::ValueKind::Ciphertext)
                throw std::runtime_error("Chain expects a device ciphertext");
            api_.validate_value(value, d);
            if (!values.emplace(id, value).second) throw std::runtime_error("Duplicate device input");
            borrowed.insert(id);
        };
        for (auto id : plan_.external_inputs)
            if (desc_.at(id)->place.kind == fhegpu::PlaceKind::Device) bind(id, device_inputs.at(id));

        // Replace each external Host -> Device transfer with a borrowed device binding.
        fhegpu::RunArtifact<PoseidonGpuValue> result;
        for (const auto *ins : per_sample_) {
            if (const auto *action = std::get_if<fhegpu::CommAction>(&ins->body);
                action && action->kind == fhegpu::CommKind::Transfer && !action->inputs.empty()
                && device_inputs.contains(action->inputs.front())) {
                if (action->inputs.size() != action->outputs.size()) throw std::runtime_error("Transfer arity");
                for (std::size_t j = 0; j < action->inputs.size(); ++j) {
                    const auto id = action->inputs[j];
                    if (desc_.at(id)->place.kind != fhegpu::PlaceKind::Host)
                        throw std::runtime_error("Expected a host input");
                    bind(action->outputs[j], device_inputs.at(id));
                    bypassed.insert(id);
                }
                continue;
            }
            if (const auto *release = std::get_if<fhegpu::ReleaseOp>(&ins->body);
                release && bypassed.contains(release->value)) continue;
            step(*ins, values, result.timing, trace, &borrowed);
        }
        for (const auto *section : {&plan_.execution, &plan_.finalization}) {
            for (const auto &ins : *section) {
                if (const auto *release = std::get_if<fhegpu::ReleaseOp>(&ins.body);
                    release && bypassed.contains(release->value)) continue;
                if (std::holds_alternative<fhegpu::CommAction>(ins.body))
                    throw std::runtime_error("Unexpected communication within device chain");
                step(ins, values, result.timing, trace, &borrowed);
            }
        }
        for (auto id : plan_.final_outputs) {
            auto &value = values.at(id);
            if (desc_.at(id)->place.kind != fhegpu::PlaceKind::Device)
                throw std::runtime_error("Expected device output");
            api_.synchronize(value);
            result.values.emplace(id, fhegpu::ArtifactValue<PoseidonGpuValue>{desc_.at(id)->place, std::move(value)});
        }
        api_.drain();
        return result;
    }

    Json initialization_timing() const { return timing_json(init_); }
    std::size_t sample_input_instructions() const { return per_sample_.size(); }
};

using Names = std::vector<std::string>;
struct ChainSample {
    std::unordered_map<std::string, PoseidonGpuValue> live;
    double input_ms = 0, online_ms = 0;
    std::size_t internal = 0, boundary = 0;
    Json timings = Json::object(), peaks = Json::object();
    std::ofstream trace;
};

std::vector<ChainSample> run_chain(
    const Json &manifest, const std::vector<fhegpu::LoadedRuntimePlan> &plans,
    PoseidonGpuApi &api, const fhegpu::BootProfile &installed, const std::string &context,
    const poseidon::PoseidonContext &ctx, poseidon::CKKSEncoder &encoder, poseidon::Encryptor &encryptor,
    Json &report, fhegpu::PrepareBackend backend) {
    const auto slots = ctx.parameters_literal()->degree() / 2;
    const auto external = manifest.at("external_inputs").get<Names>();
    const auto final = manifest.at("final_outputs").get<Names>();
    const fhegpu::Place device{fhegpu::PlaceKind::Device, 0, 0};
    const fhegpu::ValueDesc host{0, fhegpu::ValueKind::Ciphertext, {}, context,
                                 installed.output_level, 40, true, 2};
    auto high = host;
    high.place = device;
    high.id = 1;
    auto low = high;
    low.level = installed.input_level_min;
    low.id = 2;
    if (low.level != 5 || high.level != 30 || installed.output_scale_log2 != 40 ||
        installed.output_components != 2 || external.empty() || final.empty())
        throw std::runtime_error("Wrong chain profile or empty interface");
    const fhegpu::ComputeOp boot{fhegpu::ComputeKind::Boot, {2}, 1, device,
        fhegpu::BootAttrs{high.level, 40, 2, installed.profile_id, fhegpu::BootImplementation::Native}};
    const fhegpu::ComputeOp add{fhegpu::ComputeKind::AddCC, {1, 2}, 3, device};
    std::vector<ChainSample> samples(manifest.at("fixtures").size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        auto &s = samples[i];
        auto fixture = read_json(manifest.at("fixtures").at(i).get<std::string>().c_str());
        if (fixture.at("format_version") != 1 || fixture.contains("waterline") ||
            fixture.at("inputs").size() != external.size() || fixture.at("expected_outputs").size() != final.size() ||
            fixture.at("tolerances").at("atol") != 1e-5 || fixture.at("tolerances").at("rtol") != 1e-4)
            throw std::runtime_error("Incorrect chain fixture or tolerances");
        s.trace.open(manifest.at("traces").at(i).get<std::string>() + ".rank0.csv");
        if (!s.trace) throw std::runtime_error("Cannot write chain trace");
        s.trace << "rank,event,id,ordinal,consumer_ordinal,op,duration_ns\n";
        const auto start = Clock::now();
        for (std::size_t j = 0; j < external.size(); ++j) {
            auto values = fixture_values(fixture.at("inputs").at(j), j, slots);
            values.resize(slots);
            poseidon::Plaintext pt;
            encoder.encode(values, ctx.crt_context()->parms_id_map().at(high.level), std::ldexp(1., 40), pt);
            poseidon::Ciphertext ct;
            encryptor.encrypt_symmetric(pt, ct);
            auto value = transfer_value(api, host, high, PoseidonGpuValue::from_host_ciphertext(std::move(ct)));
            api.validate_value(value, high);
            if (!s.live.emplace(external[j], std::move(value)).second) throw std::runtime_error("Duplicate input");
        }
        api.drain();
        s.input_ms = elapsed_ms(start);
    }
    double init_ms = 0;
    std::size_t index = 0;
    for (const auto &stage : manifest.at("stages")) {
        const auto name = stage.at("name").get<std::string>();
        const auto kind = stage.at("kind").get<std::string>();
        const auto inputs = stage.value("inputs", Names{});
        const auto outputs = stage.at("outputs").get<Names>();
        const auto release = stage.at("release").get<Names>();
        if (name.empty() || name.find_first_of(",\r\n") != std::string::npos ||
            samples.front().timings.contains(name) || outputs.empty()) throw std::runtime_error("Invalid chain stage");
        report["stage"] = name;
        Descriptors desc;
        std::optional<EagerSession> session;
        const fhegpu::RuntimePlan *plan = nullptr;
        std::size_t expected = 0;
        std::vector<int> doublings;
        if (kind == "plan") {
            plan = &plans.at(index++).plan;
            if (plan->external_inputs.size() != inputs.size() || plan->final_outputs.size() != outputs.size())
                throw std::runtime_error("Chain plan arity");
            for (const auto &d : plan->values) desc.emplace(d.id, &d);
            expected = count_native_boots(*plan, installed.profile_id);
            session.emplace(api, *plan, desc, backend);
            const auto directory = std::filesystem::path(stage.at("bundle").get<std::string>());
            const double ms = session->initialize(directory, slots);
            if (stage.value("unlink_bundle_after", false) && !std::filesystem::remove(directory / "data.bin"))
                throw std::runtime_error("Missing transient bundle data");
            init_ms += ms;
            report["stage_initialization_ms"][name] = ms;
        } else if (kind == "sum") {
            if (stage.at("terms").size() != outputs.size()) throw std::runtime_error("Invalid sum arity");
        } else if (kind == "refresh") {
            if (inputs.size() != outputs.size()) throw std::runtime_error("Invalid refresh");
            const auto &counts = stage.at("doublings");
            const auto count = [](const Json &x) {
                if (!x.is_number_integer() || x.get<std::uint64_t>() > std::numeric_limits<int>::max())
                    throw std::runtime_error("Expected nonnegative integer doublings");
                return x.get<int>();
            };
            if (counts.is_array()) {
                if (counts.size() != inputs.size()) throw std::runtime_error("Invalid doublings length");
                for (const auto &x : counts) doublings.push_back(count(x));
            } else doublings.assign(inputs.size(), count(counts));
        } else throw std::runtime_error("Unsupported chain stage");

        for (auto &s : samples) {
            s.trace << "0,stage,0,0,," << name << ",0\n";
            const auto start = Clock::now();
            const auto publish = [&](std::size_t j, PoseidonGpuValue value) {
                api.validate_value(value, kind == "refresh" ? high : low);
                if (!s.live.emplace(outputs.at(j), std::move(value)).second)
                    throw std::runtime_error("Overwritten live buffer");
            };
            if (kind == "plan") {
                Values bound;
                for (std::size_t j = 0; j < inputs.size(); ++j) {
                    auto &value = s.live.at(inputs[j]);
                    api.validate_value(value, high);
                    bound.emplace(plan->external_inputs[j], value);
                }
                auto artifact = session->run_device(bound, s.trace);
                if (artifact.timing.boot_calls != expected) throw std::runtime_error("Internal Boot mismatch");
                s.internal += artifact.timing.boot_calls;
                for (std::size_t j = 0; j < outputs.size(); ++j)
                    publish(j, std::move(artifact.values.at(plan->final_outputs[j]).value));
            } else if (kind == "sum") {
                for (std::size_t j = 0; j < outputs.size(); ++j) {
                    const auto terms = stage.at("terms").at(j).get<Names>();
                    auto acc = s.live.at(terms.at(0));
                    api.validate_value(acc, low);
                    for (std::size_t t = 1; t < terms.size(); ++t) {
                        const auto &next = s.live.at(terms[t]);
                        api.validate_value(next, low);
                        acc = api.compute(add, {acc, next});
                    }
                    publish(j, std::move(acc));
                }
            } else {
                for (std::size_t j = 0; j < inputs.size(); ++j) {
                    const auto &value = s.live.at(inputs[j]);
                    api.validate_value(value, low);
                    const auto begin = Clock::now();
                    auto cur = api.compute(boot, {value});
                    ++s.boundary;
                    s.trace << "0,boundary," << j << ',' << j << ",,Boot," << elapsed_ns(begin) << '\n';
                    for (int k = 0; k < doublings[j]; ++k) cur = api.compute(add, {cur, cur});
                    publish(j, std::move(cur));
                }
            }
            for (const auto &buf : release)
                if (s.live.erase(buf) != 1) throw std::runtime_error("Missing release buffer");
            api.drain();
            const auto ms = elapsed_ms(start);
            s.timings[name] = ms;
            s.online_ms += ms;
            s.peaks[name] = api.waterline_measurements().devices.at(0).allocated_peak;
        }
        session.reset();
        api.drain();
        std::cout << "CHAIN stage=" << name << " done" << std::endl;
    }
    for (auto &s : samples) {
        s.trace.close();
        if (!s.trace || s.live.size() != final.size()) throw std::runtime_error("Unreleased chain inputs or trace error");
        for (const auto &name : final) api.validate_value(s.live.at(name), low);
    }
    report["shared_init_ms"] = init_ms;
    report["intermediate_decryptions"] = 0;
    report["formal_security"] = "NOT_EVALUATED";
    return samples;
}

void run_sweep(Json &report, const poseidon::PoseidonContext &ctx, PoseidonGpuApi &api,
               const poseidon::SecretKey &secret, const fhegpu::BootProfile &boot, const std::string &context) {
    const auto &parameters = *ctx.parameters_literal();
    const auto slots = parameters.degree() / 2;
    const auto s = static_cast<int>(parameters.log_scale());
    poseidon::CKKSEncoder encoder(ctx);
    poseidon::Encryptor encryptor(ctx, secret);
    poseidon::Decryptor decryptor(ctx, secret);
    const fhegpu::Place device{fhegpu::PlaceKind::Device, 0, 0};
    const fhegpu::ValueDesc host{0, fhegpu::ValueKind::Ciphertext, {}, context, boot.input_level_min, s, true, 2};
    auto input = host;
    input.place = device;
    const fhegpu::ValueDesc output{1, fhegpu::ValueKind::Ciphertext, device, context,
                                  boot.output_level, boot.output_scale_log2, true, boot.output_components};
    const fhegpu::ComputeOp op{fhegpu::ComputeKind::Boot, {input.id}, output.id, device,
        fhegpu::BootAttrs{output.level, output.scale_log2, output.components, boot.profile_id, fhegpu::BootImplementation::Native}};
    report["profile_id"] = boot.profile_id;
    report["poly_degree"] = parameters.degree();
    report["slots"] = slots;
    report["q_primes"] = primes(parameters.q());
    report["p_primes"] = primes(parameters.p());
    report["q_bits"] = Json::array();
    for (const auto &q : parameters.q()) report["q_bits"].push_back(q.bit_count());
    report["output_level"] = boot.output_level;
    report["output_scale_log2"] = boot.output_scale_log2;
    report["points"] = Json::array();
    for (const double amplitude : {0.03, 0.06, 0.12, 0.18, 0.24, 0.36, 0.48}) {
        std::vector<double> reference(slots);
        for (std::size_t i = 0; i < slots; ++i)
            reference[i] = amplitude * std::cos(14.0 * std::numbers::pi * i / slots);
        reference.front() = amplitude;
        reference[slots / 2] = -amplitude;
        poseidon::Plaintext plain;
        encoder.encode(reference, ctx.crt_context()->parms_id_map().at(input.level), std::ldexp(1.0, s), plain);
        poseidon::Ciphertext cipher;
        encryptor.encrypt_symmetric(plain, cipher);
        auto source = transfer_value(api, host, input, PoseidonGpuValue::from_host_ciphertext(std::move(cipher)));
        api.synchronize(source);
        std::vector<double> times;
        double max_re = 0, max_im = 0, sum_re = 0, sum_im = 0;
        std::size_t over = 0;
        for (int trial = 0; trial < 4; ++trial) {
            const auto start = Clock::now();
            auto result = api.compute(op, {source});
            api.synchronize(result);
            if (!trial) continue;
            times.push_back(elapsed_ms(start));
            const auto back = host_output(api, output, result);
            decryptor.decrypt(back.host_ciphertext(), plain);
            std::vector<std::complex<double>> values;
            encoder.decode(plain, values);
            if (values.size() != slots) throw std::runtime_error("Invalid decoded sweep length");
            std::size_t exceeded = 0;
            for (std::size_t i = 0; i < slots; ++i) {
                const double re = std::abs(values[i].real() - reference[i]), im = std::abs(values[i].imag());
                if (!std::isfinite(re) || !std::isfinite(im)) throw std::runtime_error("Nonfinite sweep result");
                max_re = std::max(max_re, re);
                max_im = std::max(max_im, im);
                sum_re += re * re;
                sum_im += im * im;
                exceeded += std::hypot(re, im) > 1e-3;
            }
            over = std::max(over, exceeded);
        }
        std::sort(times.begin(), times.end());
        const auto samples = slots * times.size();
        const auto rms = std::sqrt((sum_re + sum_im) / samples);
        report["points"].push_back({{"amplitude", amplitude}, {"median_ms", times[1]},
            {"max_abs_real", max_re}, {"max_abs_imag", max_im}, {"rms_real", std::sqrt(sum_re / samples)},
            {"rms_imag", std::sqrt(sum_im / samples)}, {"rms_complex", rms}, {"rel_rms", rms / amplitude},
            {"rel_max", std::max(max_re, max_im) / amplitude},
            {"slots_above_1e-3", over}});
        std::cout << "SWEEP " << amplitude << " median_ms=" << times[1] << std::endl;
    }
    api.drain();
}
}

int main(int argc, char **argv) {
    const auto start = Clock::now();
    const std::string_view first = argc > 1 ? argv[1] : "";
    const bool dump = first == "--dump-operator-spec";
    const bool sweep = first == "--amplitude-sweep";
    const bool chain = first == "--chain";
    const bool multi = !chain && !dump && !sweep && argc > 3 && std::string_view(argv[3]).starts_with("--");
    if (((dump || sweep) && argc != 5) || (!dump && !sweep && argc < (chain ? 5 : 8))) {
        std::cerr << "usage: runner PLAN SPEC FIXTURE REPORT DECODED --s2c-profile ID [--bundle DIR] [--trace CSV]\n"
                     "       runner PLAN SPEC --fixtures LIST --reports LIST --decodeds LIST --traces LIST --s2c-profile ID\n"
                     "       runner --chain MANIFEST --s2c-profile ID [--backend cpu|gpu|auto] [--rotation-limit N]\n"
                     "       runner --amplitude-sweep PATH --s2c-profile ID\n"
                     "       runner --dump-operator-spec PATH --s2c-profile ID\n";
        return 2;
    }
    Json report{{"format_version", 1}, {"passed", false}, {"stage", "arguments"}};
    std::string failure_path = sweep ? argv[2] : ((!chain && !dump && !multi) ? argv[4] : "");
    try {
        const auto paths = [](std::string_view list) {
            std::vector<std::string> result;
            do {
                const auto comma = list.find(',');
                const auto path = list.substr(0, comma);
                if (path.empty()) throw std::runtime_error("Empty path in fixture list");
                result.emplace_back(path);
                if (comma == std::string_view::npos) break;
                list.remove_prefix(comma + 1);
            } while (true);
            return result;
        };
        std::string_view profile;
        std::vector<std::string> fixtures, reports, decodeds, traces;
        std::optional<std::filesystem::path> bundle;
        auto backend = fhegpu::PrepareBackend::Auto;
        std::size_t rotation_limit = 29;
        Json manifest;
        if (chain) {
            manifest = read_json(argv[2]);
            if (manifest.at("format_version") != 1) throw std::runtime_error("Invalid chain format");
            fixtures = manifest.at("fixtures").get<Names>();
            reports = manifest.at("reports").get<Names>();
            decodeds = manifest.at("decodeds").get<Names>();
            traces = manifest.at("traces").get<Names>();
        } else if (!dump && !sweep && !multi) {
            fixtures.emplace_back(argv[3]); reports.emplace_back(argv[4]); decodeds.emplace_back(argv[5]);
        }
        for (int i = dump || sweep || multi || chain ? 3 : 6; i < argc; i += 2) {
            if (i + 1 == argc) throw std::runtime_error("Option requires an argument");
            const std::string_view flag(argv[i]), argument(argv[i + 1]);
            if (flag == "--s2c-profile") profile = argument;
            else if (flag == "--bundle" && !chain) bundle = std::filesystem::path(argument);
            else if (flag == "--backend") backend = prepare_backend(argument);
            else if (flag == "--rotation-limit") rotation_limit = std::stoul(std::string(argument));
            else if (flag == "--trace" && !multi && !chain) traces.emplace_back(argument);
            else if (flag == "--fixtures" && multi) fixtures = paths(argument);
            else if (flag == "--reports" && multi) reports = paths(argument);
            else if (flag == "--decodeds" && multi) decodeds = paths(argument);
            else if (flag == "--traces" && multi) traces = paths(argument);
            else throw std::runtime_error("Unknown argument: " + std::string(flag));
        }
        if ((multi || chain) && (fixtures.empty() || reports.size() != fixtures.size() || decodeds.size() != fixtures.size()
                      || traces.size() != fixtures.size()))
            throw std::runtime_error("All fixture, report, decoded and trace lists must have the same nonzero length");
        if (!reports.empty()) failure_path = reports.front();
        const auto &profiles = poseidon::runtime_api::s2c_bootstrap_profiles;
        if (std::find(profiles.begin(), profiles.end(), profile) == profiles.end())
            throw std::runtime_error("Unknown registered S2C Boot profile");
        report["s2c_profile"] = profile;
        report["profile_id"] = profile;
        report["runtime_real_only"] = profile == profiles[3];
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count != 1)
            throw std::runtime_error("Exactly one visible CUDA device is required");

        report["stage"] = "create_context";
        const auto context_start = Clock::now();
        auto ctx = poseidon::runtime_api::make_s2c_bootstrap_context(profile);
        const auto &parameters = *ctx.parameters_literal();
        const auto q = primes(parameters.q());
        const auto p = primes(parameters.p());
        const auto slots = parameters.degree() / 2;
        const auto context_id = "poseidon-ckks-gpu-" + std::to_string(parameters.degree()) + "-q" +
                                std::to_string(q.size()) + "-s2c";
        report["context_ms"] = elapsed_ms(context_start);
        report["actual_q_moduli"] = q;
        report["actual_p_moduli"] = p;
        report["stage"] = "key_generation";
        const auto key_start = Clock::now();
        std::string secret_audit;
        auto secret = [&] {
            AuditOutput capture;
            auto result = poseidon::runtime_api::make_s2c_bootstrap_secret(ctx, profile);
            secret_audit = capture.str();
            return result;
        }();
        poseidon::KeyGenerator keys(ctx, secret);
        if (dump || sweep) {
            PoseidonGpuApi api(context_id, ctx, 0);
            const auto boot_start = Clock::now();
            report["stage"] = "setup_gpu";
            const auto native = [&] {
                AuditOutput capture;
                auto metadata = api.configure_s2c_bootstrap(0, keys, {profile}).front();
                read_security_audit(report, secret_audit + capture.str(), parameters.hamming_weight(), q.size() == 43);
                return metadata;
            }();
            report["boot_setup_ms"] = elapsed_ms(boot_start);
            if (dump) {
                const auto output = describe_spec(ctx, native);
                fhegpu::OperatorSpecReader::read_text(output.dump());
                write_json(argv[2], output);
            } else {
                report["stage"] = "amplitude_sweep";
                run_sweep(report, ctx, api, secret, native, context_id);
                report["stage"] = "complete";
                report["passed"] = true;
                write_json(argv[2], report);
            }
            return 0;
        }

        report["stage"] = "load_artifacts";
        std::vector<fhegpu::LoadedRuntimePlan> plans;
        if (chain) {
            for (const auto &stage : manifest.at("stages"))
                if (stage.at("kind") == "plan")
                    plans.push_back(fhegpu::RuntimePlanReader::read_file(stage.at("plan").get<std::string>()));
            if (plans.empty() || manifest.at("stages").back().at("kind") != "plan" ||
                manifest.at("stages").back().at("outputs") != manifest.at("final_outputs"))
                throw std::runtime_error("Expected chain terminating in the output plan");
        } else plans.push_back(fhegpu::RuntimePlanReader::read_file(argv[1]));
        const auto &loaded = plans.back();
        const auto spec = fhegpu::OperatorSpecReader::read_file(chain ? manifest.at("spec").get<std::string>() : argv[2]);
        const auto &plan = loaded.plan;
        std::vector<int> widths;
        for (const auto modulus : q) widths.push_back(std::bit_width(modulus));
        std::vector<fhegpu::PlanRequirements> all_requirements;
        std::size_t boot_count = 0;
        std::set<std::string> bundles;
        for (const auto &item : plans) {
            const auto &plan = item.plan;
            if (chain && (!plan.plaintext_bundle || !bundles.insert(plan.plaintext_bundle->id).second))
                throw std::runtime_error("Missing or duplicate chain bundle");
            if ((plan.format_version != 2 && plan.format_version != 3) || plan.waterline
                || plan.target.world_size != 1 || plan.target.device_counts != std::vector<int>{1}
                || spec.spec.context_id != context_id || spec.spec.poly_degree != 2 * slots
                || spec.spec.rns_moduli_log2 != widths || spec.spec.default_scale_log2 != parameters.log_scale()
                || plan.final_outputs.empty())
                throw std::runtime_error("Expected the single-GPU eager V2/V3 contract and matching S2C context");
            check_encode_backend(plan, backend, multi || chain);
            all_requirements.push_back(fhegpu::PlanVerifier::verify(plan, spec, false));
            fhegpu::PlanVerifier::verify_runtime_target(plan, 0, 1, 1);
            boot_count += count_native_boots(plan, profile);
        }
        const auto &requirements = all_requirements.back();
        report["plan_format_version"] = plan.format_version;
        report["schedule_mode"] = "eager";
        report["host_boot_instructions"] = 0;
        report["boot_implementation"] = "native_device_bootstrap";
        report["secret_key_assisted_refresh"] = false;

        report["stage"] = "key_generation";
        auto relin = std::make_shared<poseidon::RelinKeys>();
        auto galois = std::make_shared<poseidon::GaloisKeys>();
        bool needs_relin = false;
        std::set<int> rotations;
        for (const auto &req : all_requirements) for (const auto &key : req.keys) {
            needs_relin |= key.kind == fhegpu::KeyKind::Relin;
            if (key.kind == fhegpu::KeyKind::Galois) rotations.insert(key.rotation_step.value());
        }
        if (rotations.size() > rotation_limit) throw std::runtime_error("RuntimePlan exceeds its rotation key budget");
        if (needs_relin) keys.create_relin_keys(*relin);
        const std::vector<int> rotation_basis(rotations.begin(), rotations.end());
        if (!rotation_basis.empty()) keys.create_galois_keys(rotation_basis, *galois);
        report["rotation_key_basis"] = rotation_basis;
        report["key_generation_ms"] = elapsed_ms(key_start);
        std::cout << "KEYS rotations=" << rotations.size() << " setup_ms=" << report["key_generation_ms"] << std::endl;

        poseidon::CKKSEncoder encoder(ctx);
        poseidon::Encryptor encryptor(ctx, secret);
        poseidon::Decryptor decryptor(ctx, secret);
        Descriptors descriptors;
        for (const auto &value : plan.values) descriptors.emplace(value.id, &value);
        report["stage"] = "setup_gpu";
        const auto api_start = Clock::now();
        PoseidonGpuApi api(spec.spec.context_id, ctx, 0, relin, galois);
        report["gpu_api_setup_ms"] = elapsed_ms(api_start);
        const auto boot_start = Clock::now();
        fhegpu::BootProfile installed;
        {
            AuditOutput capture;
            installed = api.configure_s2c_bootstrap(0, keys, {profile}).front();
            read_security_audit(report, secret_audit + capture.str(), parameters.hamming_weight(), q.size() == 43);
        }
        report["boot_setup_ms"] = elapsed_ms(boot_start);
        report["shared_setup_ms"] = elapsed_ms(start);
        std::optional<EagerSession> session;
        report["shared_init_ms"] = 0.0;
        if (multi) {
            report["stage"] = "shared_initialization";
            api.preflight(loaded.preflight_identity.empty() ? loaded.source_sha256 : loaded.preflight_identity,
                          false, plan.target, spec.spec, requirements);
            session.emplace(api, plan, descriptors, backend);
            report["shared_init_ms"] = session->initialize(bundle, slots);
            report["shared_init_timing"] = session->initialization_timing();
            report["per_sample_input_instructions"] = session->sample_input_instructions();
            std::cout << "INITIALIZED shared_ms=" << report["shared_init_ms"] << std::endl;
        }
        std::vector<ChainSample> chained;
        if (chain) {
            report["stage"] = "chain";
            for (std::size_t i = 0; i < plans.size(); ++i) {
                const auto &p = plans[i];
                api.preflight(p.preflight_identity.empty() ? p.source_sha256 : p.preflight_identity,
                              false, p.plan.target, spec.spec, all_requirements[i]);
            }
            chained = run_chain(manifest, plans, api, installed, context_id, ctx, encoder, encryptor, report, backend);
        }
        const Json common = report;
        bool passed = true;
        for (std::size_t sample = 0; sample < fixtures.size(); ++sample) {
            report = common;
            failure_path = reports[sample];
            const auto sample_start = Clock::now();
            report["stage"] = "encrypt_inputs";
            const auto fixture = read_json(fixtures[sample].c_str());
            if (fixture.contains("waterline") || fixture.at("format_version") != 1
                || fixture.at("inputs").size() != (chain ? manifest.at("external_inputs").size() : plan.external_inputs.size())
                || fixture.at("expected_outputs").size() != plan.final_outputs.size())
                throw std::runtime_error("Fixture input/output count or format differs from RuntimePlan");
            const auto &tolerances = fixture.at("tolerances");
            if (tolerances.at("atol") != 1e-5 || tolerances.at("rtol") != 1e-4)
                throw std::runtime_error("Expected the original CKKS tolerances in fixture");
            fhegpu::RunArtifact<PoseidonGpuValue> artifact;
            if (chain) {
                auto &s = chained.at(sample);
                if (s.internal != boot_count) throw std::runtime_error("Incorrect chain Boot count");
                report["input_encryption_ms"] = s.input_ms;
                report["trace_path"] = traces.at(sample);
                report["stage_timings"] = s.timings;
                report["stage_peak_allocated_bytes"] = s.peaks;
                report["internal_boot_instructions"] = s.internal;
                report["boundary_boot_instructions"] = s.boundary;
                report["native_boot_instructions"] = s.internal + s.boundary;
                report["online_execution_ms"] = s.online_ms;
                report["initialization_ms"] = report.at("shared_init_ms");
                report["total_plan_ms"] = report.at("shared_init_ms").get<double>() + s.online_ms;
                const auto outputs = manifest.at("final_outputs").get<Names>();
                for (std::size_t j = 0; j < outputs.size(); ++j) {
                    const auto id = plan.final_outputs.at(j);
                    artifact.values.emplace(id, fhegpu::ArtifactValue<PoseidonGpuValue>{
                        descriptors.at(id)->place, std::move(s.live.at(outputs[j]))});
                }
            } else {
                Values inputs;
                for (std::size_t i = 0; i < plan.external_inputs.size(); ++i) {
                    const auto id = plan.external_inputs[i];
                    const auto &description = *descriptors.at(id);
                    if (description.kind != fhegpu::ValueKind::Ciphertext || description.level != installed.output_level
                        || description.scale_log2 != parameters.log_scale() || description.components != 2
                        || description.place.kind != fhegpu::PlaceKind::Host || description.place.rank != 0)
                        throw std::runtime_error("Unexpected external ciphertext contract");
                    auto values = fixture_values(fixture.at("inputs").at(i), id, slots);
                    values.resize(slots);
                    poseidon::Plaintext plain;
                    encoder.encode(values, ctx.crt_context()->parms_id_map().at(description.level),
                                   std::ldexp(1.0, description.scale_log2), plain);
                    poseidon::Ciphertext ct;
                    encryptor.encrypt_symmetric(plain, ct);
                    inputs.emplace(id, PoseidonGpuValue::from_host_ciphertext(std::move(ct)));
                }
                report["input_encryption_ms"] = elapsed_ms(sample_start);
                if (!traces.empty()) {
                    report["trace_path"] = traces[sample];
                    if (!multi && setenv("POSEIDON_RUNTIME_TRACE", traces[sample].c_str(), 1))
                        throw std::runtime_error("Cannot set requested runtime trace");
                }
                report["stage"] = "execute_complete_plan";
                const auto execution_start = Clock::now();
                artifact = [&] {
                    if (session) return session->run(inputs, traces[sample]);
                    fhegpu::SequentialRuntime<PoseidonGpuApi> runtime(0, 1, 1, api);
                    return runtime.run(loaded, {spec, bundle, false, bundle_options()}, inputs);
                }();
                report["runtime_ms"] = elapsed_ms(execution_start);
                report["runtime_timing"] = timing_json(artifact.timing);
                for (const auto *metric : {"initialization_ms", "online_execution_ms", "total_plan_ms"})
                    report[metric] = report.at("runtime_timing").at(metric);
                if (!multi) report["shared_init_ms"] = report["initialization_ms"];
                if (artifact.timing.boot_calls != boot_count)
                    throw std::runtime_error("Native Boot call count differs from verified plan");
                report["native_boot_instructions"] = artifact.timing.boot_calls;
            }
            const auto measured = api.waterline_measurements();
            report["device_measurements"] = Json::array();
            for (const auto &device : measured.devices) {
                report["device_measurements"].push_back({{"allocated_peak_bytes", device.allocated_peak},
                    {"pool_reserved_bytes", device.pool_reserved}, {"gpu_encode_ms", device.gpu_encode_nanoseconds / 1e6},
                    {"gpu_encode_calls", device.gpu_encode_calls}, {"gpu_raw_h2d_ms", device.gpu_raw_h2d_nanoseconds / 1e6}});
            }

            report["stage"] = "decode_outputs";
            std::ofstream decoded(decodeds[sample]);
            if (!decoded) throw std::runtime_error("Cannot open decoded output");
            decoded << "{\"format_version\":1,\"slots_per_output\":" << slots << ",\"outputs\":[\n";
            double max_real = 0, max_imag = 0, max_complex = 0, j_real = 0, j_imag = 0, j = 0;
            std::size_t bad = 0;
            for (std::size_t i = 0; i < plan.final_outputs.size(); ++i) {
                const auto id = plan.final_outputs[i];
                const auto &reference_row = fixture.at("expected_outputs").at(i);
                const auto &description = *descriptors.at(id);
                auto reference = fixture_values(reference_row, id, slots);
                const auto prefix = reference.size();
                reference.resize(slots);
                auto host = host_output(api, description, artifact.values.at(id).value);
                poseidon::Plaintext plain;
                decryptor.decrypt(host.host_ciphertext(), plain);
                std::vector<std::complex<double>> values;
                encoder.decode(plain, values);
                if (values.size() != slots) throw std::runtime_error("Unexpected decoded slot count");
                std::vector<double> real, imag;
                real.reserve(slots);
                imag.reserve(slots);
                for (std::size_t s = 0; s < slots; ++s) {
                    const double a = std::abs(values[s].real() - reference[s]), b = std::abs(values[s].imag());
                    if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("Nonfinite decoded slot");
                    const double tolerance = 1e-5 + 1e-4 * std::abs(reference[s]), error = std::hypot(a, b);
                    max_real = std::max(max_real, a);
                    max_imag = std::max(max_imag, b);
                    max_complex = std::max(max_complex, error);
                    j_real = std::max(j_real, a / tolerance);
                    j_imag = std::max(j_imag, b / tolerance);
                    j = std::max(j, error / tolerance);
                    bad += error > tolerance;
                    real.push_back(values[s].real());
                    imag.push_back(values[s].imag());
                }
                if (i) decoded << ",\n";
                decoded << Json({{"name", reference_row.at("name")}, {"value_id", id}, {"prefix_size", prefix},
                                 {"real", std::move(real)}, {"imaginary", std::move(imag)}}).dump();
            }
            decoded << "\n]}\n";
            decoded.close();
            if (!decoded) throw std::runtime_error("Cannot write decoded output");
            report["main_entry_to_all_outputs_ms"] = elapsed_ms(start);
            if (chain) report["final_decode_ms"] = elapsed_ms(sample_start);
            else report["sample_wall_ms"] = elapsed_ms(sample_start);
            report["slots_per_output"] = slots;
            report["comparison"] = {{"slots_checked", slots * plan.final_outputs.size()},
                {"max_abs_real", max_real}, {"max_abs_imag", max_imag}, {"max_abs_complex", max_complex},
                {"J_real", j_real}, {"J_imag", j_imag}, {"J", j}, {"bad_slots", bad}, {"nonfinite_slots", 0}};
            report["passed"] = bad == 0;
            report["stage"] = "complete";
            write_json(failure_path.c_str(), report);
            std::cout << "DECODED sample=" << sample << " online_ms=" << report["online_execution_ms"] << std::endl;
            passed &= bad == 0;
        }
        return passed ? 0 : 1;
    } catch (const std::exception &error) {
        report["error"] = error.what();
        report["main_entry_to_failure_ms"] = elapsed_ms(start);
        std::cerr << "FAIL at " << report.at("stage") << ": " << error.what() << '\n';
        if (!failure_path.empty()) {
            try { write_json(failure_path.c_str(), report); }
            catch (const std::exception &write_error) { std::cerr << write_error.what() << '\n'; }
        }
        return 2;
    }
}
