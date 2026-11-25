#include "poseidon/advance/silu_bootstrap.h"
#include "poseidon/advance/bootstrapper.h"
#include "poseidon/util/json.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

namespace poseidon
{
namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(message);
}

unsigned polynomial_depth(unsigned degree)
{
    unsigned result = 0;
    for (; degree; degree >>= 1) ++result;
    return result;
}

void check_state(const Ciphertext &value, unsigned level, double scale)
{
    if (value.level() != level || !std::isfinite(value.scale()) ||
        std::abs(value.scale() / scale - 1) > 1e-4)
        throw std::runtime_error("SiLU bootstrap level/scale contract failed");
}
}

SiluBootstrapProfile SiluBootstrapProfile::load(const std::filesystem::path &path)
{
    std::ifstream stream(path);
    require(bool(stream), "cannot open SiLU bootstrap profile");
    const auto data = nlohmann::json::parse(stream);
    require((data.at("format") == "POSEIDON_SILU_BOOTSTRAP_V1" && data.at("target") == "silu") ||
            data.at("format") == "POSEIDON_FUNCTIONAL_BOOTSTRAP_V1",
            "invalid SiLU bootstrap profile format/target");
    require(data.at("carrier_bound") == 12 && data.at("doublings") == 3,
            "unsupported SiLU bootstrap carrier");
    SiluBootstrapProfile result;
    result.target = data.at("target").get<std::string>();
    result.center = data.value("center", 0.0);
    result.bound = data.at("bound").get<double>();
    result.phase = data.at("phase").get<double>();
    result.constant = data.at("constant").get<double>();
    result.sampled_error = data.at("sampled_max_abs_error").get<double>();
    result.cosine = data.at("cosine").get<std::vector<double>>();
    result.sine = data.at("sine").get<std::vector<double>>();
    require(data.at("degree") == result.cosine.size(), "SiLU profile degree mismatch");
    for (const auto &coefficient : data.at("carrier"))
    {
        require(coefficient.is_array() && coefficient.size() == 2, "invalid carrier coefficient");
        result.carrier.emplace_back(coefficient.at(0).get<double>(), coefficient.at(1).get<double>());
    }
    result.validate();
    return result;
}

void SiluBootstrapProfile::validate() const
{
    require((target == "silu" || target == "identity" || target == "rsqrt") && std::isfinite(center),
            "unsupported functional bootstrap target/center");
    require(std::isfinite(bound) && bound > 0 && std::isfinite(phase) && phase > 0 && phase < .5,
            "invalid SiLU profile bound/phase");
    require(target != "rsqrt" || center > bound,
            "inverse square root profile must have a positive interval");
    require(std::isfinite(constant) && std::isfinite(sampled_error) && sampled_error >= 0,
            "invalid SiLU profile constant/error");
    require((cosine.size() == 15 || cosine.size() == 31) && sine.size() == cosine.size() &&
            carrier.size() == 32, "unsupported SiLU profile coefficient counts");
    for (std::size_t k = 0; k < cosine.size(); ++k)
        require(std::isfinite(cosine[k]) && std::isfinite(sine[k]), "nonfinite SiLU coefficient");
    for (const auto c : carrier)
        require(std::isfinite(c.real()) && std::isfinite(c.imag()), "nonfinite carrier coefficient");
    require(carrier.back() != std::complex<double>{} &&
            (cosine.back() != 0 || sine.back() != 0), "zero leading bootstrap coefficient");
}

double SiluBootstrapProfile::evaluate(double input) const
{
    validate();
    require(std::isfinite(input) && std::abs(input - center) <= bound, "functional bootstrap plaintext input outside profile");
    const double theta = 2 * std::acos(-1.0) * phase * (input - center) / bound;
    double value = constant;
    for (std::size_t k = 0; k < cosine.size(); ++k)
        value += cosine[k] * std::cos((k + 1) * theta) + sine[k] * std::sin((k + 1) * theta);
    return value;
}

void SiluBootstrapPlan::validate() const
{
    require(transform_depth == 2 || transform_depth == 3, "SiLU DFT depth must be 2 or 3");
    require(harmonic_degree == 15 || harmonic_degree == 31, "SiLU degree must be 15 or 31");
    require(extra_output_levels <= 16, "SiLU extra level budget must be <=16");
    require(working_modulus_bits >= 41 && working_modulus_bits <= 60,
            "SiLU working modulus bits must be 41..60");
}

unsigned SiluBootstrapPlan::nonlinear_depth() const
{
    return polynomial_depth(31) + 3 + polynomial_depth(harmonic_degree);
}

std::vector<std::uint32_t> SiluBootstrapPlan::modulus_bits() const
{
    validate();
    std::vector<std::uint32_t> bits(1, working_modulus_bits);
    bits.insert(bits.end(), output_level(), 40);
    bits.insert(bits.end(), transform_depth + nonlinear_depth(), working_modulus_bits);
    return bits;
}

PreparedSiluBootstrap::PreparedSiluBootstrap(const PoseidonContext &context, CKKSEncoder &encoder,
                                           SiluBootstrapPlan plan, SiluBootstrapProfile profile,
                                           const PreparedSiluBootstrap *reuse_transforms,
                                           double input_scale)
    : context_(context), encoder_(encoder), plan_(plan), profile_(std::move(profile)),
      input_scale_(input_scale)
{
    plan_.validate();
    profile_.validate();
    require(std::isfinite(input_scale_) && input_scale_ > 0,
            "functional bootstrap requires a finite positive input scale");
    const auto &params = *context_.parameters_literal();
    require(params.scheme() == CKKS && params.q0_level() == 0 &&
            params.log_slots() == params.log_n() - 1 && params.hamming_weight() == 32,
            "SiLU bootstrap requires full-slot CKKS, q0_level=0 and H=32");
    require(params.scale() == plan_.application_scale &&
            encoder_.slot_count() == (std::size_t(1) << params.log_slots()),
            "SiLU bootstrap encoder/context scale mismatch");
    const auto bits = plan_.modulus_bits();
    require(params.q().size() == bits.size() && profile_.cosine.size() == plan_.harmonic_degree,
            "SiLU bootstrap plan/context/profile mismatch");
    for (std::size_t k = 0; k < bits.size(); ++k)
        require(params.q()[k].bit_count() == bits[k], "SiLU bootstrap Q bit-width mismatch");

    if (reuse_transforms)
        require(&reuse_transforms->context_ == &context_ &&
                reuse_transforms->plan_.max_level() == plan_.max_level() &&
                reuse_transforms->plan_.transform_depth == plan_.transform_depth,
                "functional bootstrap shared transform context/plan mismatch");
    if (reuse_transforms && reuse_transforms->input_scale_ == input_scale_ &&
        reuse_transforms->profile_.bound == profile_.bound &&
        reuse_transforms->profile_.phase == profile_.phase)
        stc_ = reuse_transforms->stc_;
    else
    {
        stc_ = std::make_shared<LinearMatrixGroup>();
        HomomorphicDFTMatrixLiteral stc_literal(decode, params.log_n(), params.log_slots(),
            plan_.transform_depth, std::vector<std::uint32_t>(plan_.transform_depth, 1), true, 1, false, 1);
        auto matrices = stc_literal.gen_matrices();
        const double q0 = static_cast<double>(params.q().front().value());
        // Raw coefficients after StC become q0*phase*x/B. After ModRaise,
        // interpreting at q0 makes the CtS message integer+phase*x/B.
        // The actual input scale may differ slightly from 2^40 after a rescale.
        // The gain includes the inverse of evaluate()'s explicit working-unit
        // change; no fractional scale-one correction to a product is rounded away.
        const double gain = q0 / input_scale_ * profile_.phase / profile_.bound;
        // Distribute the gain instead of making just the last stage extremely
        // small (large residual bounds) or large (small RMS variances). Both
        // matrix encodings then retain useful precision at the same modulus bits.
        const double stage_gain = std::pow(gain, 1.0 / matrices.size());
        for (auto &matrix : matrices)
            for (auto &[rotation, diagonal] : matrix)
                for (auto &entry : diagonal) entry *= stage_gain;
        stc_->data().resize(matrices.size());
        stc_->set_step(1);
        for (unsigned j = 0; j < matrices.size(); ++j)
        {
            const auto level = plan_.transform_depth - j;
            gen_linear_transform_bsgs(stc_->data()[j], stc_->rot_index(), encoder_, matrices[j],
                level, static_cast<double>(params.q()[level].value()), 1, params.log_slots());
        }
    }
    if (reuse_transforms)
    {
        cts_ = reuse_transforms->cts_;
    }
    else
    {
        cts_ = std::make_shared<LinearMatrixGroup>();
        HomomorphicDFTMatrixLiteral cts_literal(encode, params.log_n(), params.log_slots(),
            plan_.max_level(), std::vector<std::uint32_t>(plan_.transform_depth, 1),
            true, 1.0 / 12, false, 1);
        cts_literal.create(*cts_, encoder_, 1);
    }
    carrier_ = Polynomial(profile_.carrier, -1, 1, 31, Chebyshev, true);
    std::vector<std::complex<double>> coefficients(plan_.harmonic_degree + 1);
    coefficients[0] = profile_.constant / 2;
    for (unsigned k = 1; k <= plan_.harmonic_degree; ++k)
        coefficients[k] = std::complex<double>(profile_.cosine[k - 1], -profile_.sine[k - 1]) / 2.0;
    harmonic_ = Polynomial(coefficients, 0, 0, plan_.harmonic_degree, Monomial, true);
}

std::vector<int> PreparedSiluBootstrap::rotations() const
{
    std::set<int> steps{0};
    steps.insert(stc_->rot_index().begin(), stc_->rot_index().end());
    steps.insert(cts_->rot_index().begin(), cts_->rot_index().end());
    if (plan_.guard_first_slot) { steps.insert(-1); steps.insert(1); }
    return {steps.begin(), steps.end()};
}

void PreparedSiluBootstrap::validate_input(const Ciphertext &input, unsigned minimum_level,
                                         double expected_scale) const
{
    require(input.is_valid() && input.size() == 2 && input.is_ntt_form(),
            "SiLU bootstrap requires a valid size-2 NTT ciphertext");
    require(bool(context_.crt_context()->get_context_data(input.parms_id())),
            "SiLU bootstrap input belongs to another context");
    require(input.level() >= minimum_level && std::isfinite(input.scale()) &&
            std::abs(input.scale() / expected_scale - 1) <= 1e-12,
            "SiLU bootstrap insufficient input levels or incorrect scale");
}

void PreparedSiluBootstrap::evaluate(const Ciphertext &gate, Ciphertext &output,
    EvaluatorCkksBase &evaluator, const RelinKeys &relin, const GaloisKeys &rotations,
    const Observer &observer) const
{
    validate_input(gate, plan_.transform_depth, input_scale_);
    auto observe = [&](const char *name, const Ciphertext &value) { if (observer) observer(name, value); };
    Ciphertext value;
    evaluator.drop_modulus(gate, value, plan_.transform_depth);
    if (plan_.guard_first_slot) evaluator.rotate(value, value, -1, rotations);
    // Change the StC working unit, with the exact inverse change already in
    // gain=q0/input_scale*phase/bound. If R=input_scale/application_scale,
    // the working message is R*x and its center is R*center, so raw StC
    // coefficients still encode q0*phase*(x-center)/bound. This is essential
    // for scale56 variances: the final L1 multiplication must fit in 82 bits.
    // No decoded value, approximate correction, or extra level is involved.
    const double working_ratio = input_scale_ / plan_.application_scale;
    value.scale() = plan_.application_scale;
    if (profile_.center != 0)
        evaluator.add_const(value, -profile_.center * working_ratio, value, encoder_);
    evaluator.dft(value, *stc_, value, rotations);
    check_state(value, 0, plan_.application_scale);
    observe("stc", value);
    Bootstrapper raiser(context_, evaluator, encoder_, context_.parameters_literal()->log_slots(),
                        12, plan_.application_scale, plan_.application_scale);
    Ciphertext raised;
    raiser.mod_raise(value, raised);
    const double q0 = static_cast<double>(context_.parameters_literal()->q().front().value());
    raised.scale() = q0; // intentional change of unit; paired with the final StC gain
    observe("modraise", raised);
    evaluator.dft(raised, *cts_, value, rotations);
    Ciphertext conjugated;
    evaluator.conjugate(value, rotations, conjugated);
    evaluator.add(value, conjugated, value); // original REAL message coefficient half
    const auto cts_level = plan_.max_level() - plan_.transform_depth;
    check_state(value, cts_level, q0);
    observe("cts", value);
    evaluator.evaluate_frozen_polynomial(carrier_, value, value, q0, relin, encoder_);
    check_state(value, cts_level - polynomial_depth(31), q0);
    observe("carrier", value);
    for (unsigned j = 0; j < 3; ++j)
    {
        evaluator.multiply_relin_dynamic(value, value, value, relin);
        evaluator.rescale_dynamic(value, value, q0);
    }
    observe("periodic", value);
    evaluator.evaluate_frozen_polynomial(harmonic_, value, value, plan_.application_scale, relin, encoder_);
    evaluator.conjugate(value, rotations, conjugated);
    evaluator.add(value, conjugated, value);
    if (plan_.guard_first_slot) evaluator.rotate(value, value, 1, rotations);
    check_state(value, plan_.output_level(), plan_.application_scale);
    observe("output", value);
    output = std::move(value);
}

void PreparedSiluBootstrap::evaluate_swiglu_product(const Ciphertext &gate, const Ciphertext &up,
    Ciphertext &output, EvaluatorCkksBase &evaluator, const RelinKeys &relin,
    const GaloisKeys &rotations, const Observer &observer) const
{
    validate_input(up, plan_.output_level(), plan_.application_scale);
    Ciphertext activated, aligned_up;
    evaluate(gate, activated, evaluator, relin, rotations, observer);
    evaluator.drop_modulus(up, aligned_up, plan_.output_level());
    evaluator.multiply_relin_dynamic(activated, aligned_up, activated, relin);
    evaluator.rescale_dynamic(activated, activated, plan_.application_scale);
    check_state(activated, plan_.output_level() - 1, plan_.application_scale);
    if (observer) observer("swiglu_product", activated);
    output = std::move(activated);
}

} // namespace poseidon
