#pragma once

#include "poseidon/advance/homomorphic_dft.h"
#include "poseidon/evaluator/evaluator_ckks_base.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace poseidon
{

// Bound-specific frozen fit: c0 + sum(a_k*cos(k*theta)+b_k*sin(k*theta)),
// theta=2*pi*phase*(x-center)/bound. Coefficients are in actual target output units.
// sampled_error is diagnostic data, not a certified error bound.
struct SiluBootstrapProfile
{
    // Existing SiLU profiles remain compatible. Compact-network refresh and
    // RMSNorm profiles use the same periodic bootstrap with a different target.
    std::string target = "silu";
    double center = 0;
    double bound = 0;
    double phase = 0;
    double constant = 0;
    double sampled_error = 0;
    std::vector<double> cosine, sine;
    std::vector<std::complex<double>> carrier;

    static SiluBootstrapProfile load(const std::filesystem::path &path);
    void validate() const;
    double evaluate(double input) const;
};

struct SiluBootstrapPlan
{
    unsigned transform_depth = 2;
    unsigned harmonic_degree = 31;
    unsigned extra_output_levels = 0;
    // Bootstrap working primes (including q0); application primes stay 40 bits.
    unsigned working_modulus_bits = 45;
    // Rotate by one slot around the functional kernel so its largest rounding
    // error lands in the final physical slot, which Qwen reserves as padding.
    // Every logical value is restored to its original position afterwards.
    bool guard_first_slot = false;
    static constexpr double application_scale = 1099511627776.0;
    unsigned output_level() const { return transform_depth + 2 + extra_output_levels; }
    unsigned nonlinear_depth() const;
    unsigned max_level() const { return output_level() + transform_depth + nonlinear_depth(); }
    std::vector<std::uint32_t> modulus_bits() const;
    void validate() const;
};

// CPU native S2C-first functional bootstrap for FULL-SLOT REAL messages.
// Reuses the trigonometric carrier construction in Trident/resnet20, with an
// explicit SiLU target and bound contract. No secret key or host refresh.
// Experimental K=12/H=32, scale40 profile; not a security parameter preset.
// Caller must establish |gate[i]-center|<=profile.bound on ALL physical slots.
// Each concurrent caller must own its evaluator, encoder, and prepared object.
class PreparedSiluBootstrap
{
public:
    using Observer = std::function<void(const std::string &, const Ciphertext &)>;
    PreparedSiluBootstrap(const PoseidonContext &context, CKKSEncoder &encoder,
                          SiluBootstrapPlan plan, SiluBootstrapProfile profile,
                          const PreparedSiluBootstrap *reuse_transforms = nullptr,
                          double input_scale = SiluBootstrapPlan::application_scale);

    const SiluBootstrapPlan &plan() const { return plan_; }
    const SiluBootstrapProfile &profile() const { return profile_; }
    double input_scale() const { return input_scale_; }
    std::vector<int> rotations() const;

    // In-place input/output is supported. Returns scale40 at output_level().
    void evaluate(const Ciphertext &gate, Ciphertext &output, EvaluatorCkksBase &evaluator,
                  const RelinKeys &relin, const GaloisKeys &rotations,
                  const Observer &observer = {}) const;

    // Native SwiGLU nonlinear kernel: bootstrap_silu(gate) * up.
    // Both projections must already be computed. Up must have scale40 and
    // level >= output_level(); result consumes one additional level. All
    // aliases (including output==up or output==gate) are supported.
    void evaluate_swiglu_product(const Ciphertext &gate, const Ciphertext &up,
                                Ciphertext &output, EvaluatorCkksBase &evaluator,
                                const RelinKeys &relin, const GaloisKeys &rotations,
                                const Observer &observer = {}) const;

private:
    void validate_input(const Ciphertext &input, unsigned minimum_level, double expected_scale) const;
    const PoseidonContext &context_;
    CKKSEncoder &encoder_;
    SiluBootstrapPlan plan_;
    SiluBootstrapProfile profile_;
    double input_scale_;
    std::shared_ptr<LinearMatrixGroup> stc_, cts_;
    Polynomial carrier_, harmonic_;
};

} // namespace poseidon
