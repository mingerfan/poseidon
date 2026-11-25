#include "poseidon/advance/silu_bootstrap.h"
#include "poseidon/decryptor.h"
#include "poseidon/encryptor.h"
#include "poseidon/factory/poseidon_factory.h"
#include "poseidon/keygenerator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

using namespace poseidon;
namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}
template <typename F> void rejected(F action)
{
    try { action(); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("invalid input was accepted");
}
void identical(const Ciphertext &a, const Ciphertext &b)
{
    require(a.parms_id() == b.parms_id() && a.scale() == b.scale() && a.size() == b.size(),
            "ciphertext metadata changed");
    const auto words = a.size() * a.poly_modulus_degree() * a.coeff_modulus_size();
    require(std::equal(a.data(), a.data() + words, b.data()), "ciphertext residues changed");
}
double silu(double x) { return x * (1 + std::tanh(x / 2)) / 2; }
}

int main(int argc, char **argv) try
{
    std::cout << std::unitbuf;
    require(argc >= 2 && argc <= 4, "usage: test_silu_bootstrap PROFILE [logN=10] [DFT-depth=2]");
    const unsigned logn = argc > 2 ? std::stoul(argv[2]) : 10;
    require(logn >= 8 && logn <= 16, "test logN must be 8..16");
    auto profile = SiluBootstrapProfile::load(argv[1]);
    const auto original_profile = profile;
    rejected([&] { profile.phase = .5; profile.validate(); });
    profile = original_profile;
    rejected([&] { profile.sine.pop_back(); profile.validate(); });
    profile = original_profile;
    rejected([&] { profile.evaluate(profile.bound * 1.01); });
    // An independent uniform-grid oracle validates the serialized actual-unit
    // fit, including negative outputs and the nonhomogeneous bound dependence.
    double sampled_error = 0;
    for (unsigned j = 0; j <= 20000; ++j)
    {
        const double x = profile.bound * (-1 + 2.0 * j / 20000);
        sampled_error = std::max(sampled_error, std::abs(profile.evaluate(x) - silu(x)));
    }
    require(sampled_error <= profile.sampled_error * 1.01 + 1e-12, "serialized fit error mismatch");
    require(sampled_error < 1e-5, "test profile must meet the 1e-5 plaintext target");

    SiluBootstrapPlan plan;
    plan.harmonic_degree = profile.cosine.size();
    if (argc > 3) plan.transform_depth = std::stoul(argv[3]);
    ParametersLiteral params(CKKS, logn, logn - 1, 40, 32, 0, 0, {}, {}, sec_level_type::none);
    params.set_log_modulus(plan.modulus_bits(), {51});
    PoseidonFactory::get_instance()->set_device_type(DEVICE_SOFTWARE);
    auto context = PoseidonFactory::get_instance()->create_poseidon_context(params);
    auto evaluator = PoseidonFactory::get_instance()->create_ckks_evaluator(context);
    CKKSEncoder encoder(context);
    auto mismatched = plan;
    mismatched.harmonic_degree = plan.harmonic_degree == 15 ? 31 : 15;
    rejected([&] { PreparedSiluBootstrap invalid(context, encoder, mismatched, profile); });
    PreparedSiluBootstrap prepared(context, encoder, plan, profile);
    KeyGenerator generator(context);
    PublicKey pk;
    generator.create_public_key(pk);
    RelinKeys relin;
    generator.create_relin_keys(relin);
    GaloisKeys rotations;
    const auto required_rotations = prepared.rotations();
    std::set<int> rotation_steps(required_rotations.begin(), required_rotations.end());
    // Dense 8->16->8 FFN below uses these small rectangular diagonals.
    for (int shift = -15; shift <= 15; ++shift) rotation_steps.insert(shift);
    generator.create_galois_keys(std::vector<int>(rotation_steps.begin(), rotation_steps.end()), rotations);
    Encryptor encryptor(context, pk);
    Decryptor decryptor(context, generator.secret_key());
    std::vector<double> gate(encoder.slot_count()), up(gate.size());
    for (std::size_t j = 0; j < gate.size(); ++j)
        gate[j] = profile.bound * (-1 + 2.0 * j / (gate.size() - 1));
    gate[3] = 0;
    gate[4] = -1e-8;
    gate[5] = 1e-8;
    gate[6] = -std::min(profile.bound, 1.2784645427610738); // SiLU's negative minimum
    std::mt19937 random(1339);
    std::shuffle(gate.begin(), gate.end(), random);
    for (std::size_t j = 0; j < up.size(); ++j)
        up[j] = 2 * std::sin(.17 * j);
    if (logn == 13)
    {
        // Qwen3-0.6B FFN width: 3072 meaningful coordinates and 1024
        // physical padding slots, all carried by a full-slot N=8192 context.
        std::fill(gate.begin() + 3072, gate.end(), 0);
        std::fill(up.begin() + 3072, up.end(), 0);
    }
    auto encrypt = [&](const std::vector<double> &values, unsigned level) {
        Plaintext pt;
        encoder.encode(values, plan.application_scale, pt);
        Ciphertext ct;
        encryptor.encrypt(pt, ct);
        evaluator->drop_modulus(ct, ct, level);
        return ct;
    };
    auto decode = [&](const Ciphertext &ct) {
        Plaintext pt;
        decryptor.decrypt(ct, pt);
        std::vector<std::complex<double>> values;
        encoder.decode(pt, values);
        return values;
    };
    auto gate_ct = encrypt(gate, plan.transform_depth);
    const auto gate_saved = gate_ct;
    auto up_ct = encrypt(up, plan.output_level());
    const auto up_saved = up_ct;
    auto invalid = gate_ct;
    evaluator->drop_modulus(invalid, invalid, plan.transform_depth - 1);
    Ciphertext output;
    rejected([&] { prepared.evaluate(invalid, output, *evaluator, relin, rotations); });
    invalid = gate_ct;
    invalid.scale() *= 2;
    rejected([&] { prepared.evaluate(invalid, output, *evaluator, relin, rotations); });
    rejected([&] { prepared.evaluate(Ciphertext{}, output, *evaluator, relin, rotations); });
    // Validate the up branch before doing any bootstrap work.
    unsigned observations = 0;
    rejected([&] { prepared.evaluate_swiglu_product(gate_ct, gate_ct, output, *evaluator,
        relin, rotations, [&](const auto &, const auto &) { ++observations; }); });
    require(observations == 0, "invalid up branch performed bootstrap work");

    auto observer = [&](const std::string &stage, const Ciphertext &ct) {
        if (stage != "cts" && stage != "periodic") return;
        auto values = decode(ct);
        double error = 0;
        for (std::size_t j = 0; j < values.size(); ++j)
        {
            const double theta = 2 * std::acos(-1.0) * profile.phase * gate[j] / profile.bound;
            if (stage == "cts")
            {
                const double delta = 12 * values[j].real() - theta / (2 * std::acos(-1.0));
                error = std::max(error, std::abs(delta - std::round(delta)));
                require(std::abs(values[j]) <= 1, "CtS carrier input outside [-1,1]");
            }
            else error = std::max(error, std::abs(values[j] - std::exp(std::complex<double>(0, theta))));
        }
        require(std::isfinite(error) && error < 1e-5, "bootstrap carrier semantic check failed");
        std::cout << "stage=" << stage << " max_error=" << error << '\n';
    };
    const auto begin = std::chrono::steady_clock::now();
    prepared.evaluate(gate_ct, output, *evaluator, relin, rotations, observer);
    identical(gate_ct, gate_saved);
    auto values = decode(output);
    double fit_error = 0, exact_error = 0;
    for (std::size_t j = 0; j < values.size(); ++j)
    {
        fit_error = std::max(fit_error, std::abs(values[j] - profile.evaluate(gate[j])));
        exact_error = std::max(exact_error, std::abs(values[j] - silu(gate[j])));
    }
    require(std::isfinite(fit_error) && fit_error < 1e-5 && exact_error < 2e-5,
            "native SiLU error exceeded fixed tolerance");
    auto alias = gate_ct;
    prepared.evaluate(alias, alias, *evaluator, relin, rotations);
    identical(output, alias);

    Ciphertext product;
    prepared.evaluate_swiglu_product(gate_ct, up_ct, product, *evaluator, relin, rotations);
    identical(gate_ct, gate_saved);
    identical(up_ct, up_saved);
    values = decode(product);
    double product_error = 0;
    for (std::size_t j = 0; j < values.size(); ++j)
        product_error = std::max(product_error, std::abs(values[j] - silu(gate[j]) * up[j]));
    require(std::isfinite(product_error) && product_error < 4e-5, "SwiGLU product error exceeded tolerance");
    require(product.level() == plan.output_level() - 1, "SwiGLU product level mismatch");
    alias = up_ct;
    prepared.evaluate_swiglu_product(gate_ct, alias, alias, *evaluator, relin, rotations);
    identical(product, alias);
    alias = gate_ct;
    prepared.evaluate_swiglu_product(alias, up_ct, alias, *evaluator, relin, rotations);
    identical(product, alias);
    // Continue on the SAME encrypted output; no intermediate encryption.
    prepared.evaluate(output, output, *evaluator, relin, rotations);
    values = decode(output);
    double repeated_error = 0;
    for (std::size_t j = 0; j < values.size(); ++j)
        repeated_error = std::max(repeated_error, std::abs(values[j] - silu(silu(gate[j]))));
    require(std::isfinite(repeated_error) && repeated_error < 4e-5, "repeated SiLU bootstrap failed");

    // Complete synthetic FFN with Qwen's equations, using independent dense
    // FP64 matrix products as the oracle. Only the initial hidden state is
    // encrypted; gate/up projections, functional bootstrap, product and down
    // projection execute on one continuous ciphertext graph.
    using Matrix = std::vector<std::vector<double>>;
    Matrix gate_weight(16, std::vector<double>(8)), up_weight = gate_weight;
    Matrix down_weight(8, std::vector<double>(16));
    std::vector<double> hidden(8);
    for (unsigned j = 0; j < 8; ++j) hidden[j] = .3 * std::cos(.7 * j);
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 8; ++j)
        {
            gate_weight[i][j] = std::sin(.3 * i + .7 * j);
            up_weight[i][j] = .2 * std::cos(.4 * i - .8 * j);
            down_weight[j][i] = .1 * std::sin(.2 * i + .6 * j);
        }
    auto dense = [](const Matrix &weight, const std::vector<double> &input) {
        std::vector<double> result(weight.size());
        for (unsigned i = 0; i < weight.size(); ++i)
            for (unsigned j = 0; j < input.size(); ++j) result[i] += weight[i][j] * input[j];
        return result;
    };
    auto reference_gate = dense(gate_weight, hidden);
    double maximum = 0;
    for (const auto value : reference_gate) maximum = std::max(maximum, std::abs(value));
    for (auto &row : gate_weight)
        for (auto &weight : row) weight *= .8 * profile.bound / maximum;
    reference_gate = dense(gate_weight, hidden);
    auto reference_product = dense(up_weight, hidden);
    for (unsigned j = 0; j < 16; ++j) reference_product[j] *= silu(reference_gate[j]);
    const auto reference_ffn = dense(down_weight, reference_product);
    auto encrypted_linear = [&](const Matrix &weight, const Ciphertext &input) {
        const int rows = weight.size(), columns = weight[0].size();
        const auto level = context.crt_context()->get_context_data(input.parms_id());
        const double plain_scale = static_cast<double>(level->coeff_modulus().back().value())
                                   * plan.application_scale / input.scale();
        Ciphertext result;
        bool first = true;
        for (int shift = 1 - rows; shift < columns; ++shift)
        {
            std::vector<double> diagonal(encoder.slot_count());
            for (int row = 0; row < rows; ++row)
                if (row + shift >= 0 && row + shift < columns)
                    diagonal[row] = weight[row][row + shift];
            Ciphertext rotated = input, term;
            if (shift) evaluator->rotate(input, rotated, shift, rotations);
            Plaintext pt;
            encoder.encode(diagonal, input.parms_id(), plain_scale, pt);
            evaluator->multiply_plain(rotated, pt, term);
            if (first) result = std::move(term);
            else evaluator->add(result, term, result);
            first = false;
        }
        evaluator->rescale_dynamic(result, result, plan.application_scale);
        return result;
    };
    std::vector<double> hidden_slots(encoder.slot_count());
    std::copy(hidden.begin(), hidden.end(), hidden_slots.begin());
    const auto hidden_ct = encrypt(hidden_slots, plan.max_level());
    const auto projected_gate = encrypted_linear(gate_weight, hidden_ct);
    const auto projected_up = encrypted_linear(up_weight, hidden_ct);
    prepared.evaluate_swiglu_product(projected_gate, projected_up, product, *evaluator, relin, rotations);
    const auto down = encrypted_linear(down_weight, product);
    values = decode(down);
    double ffn_error = 0;
    for (unsigned j = 0; j < values.size(); ++j)
        ffn_error = std::max(ffn_error, std::abs(values[j] - (j < 8 ? reference_ffn[j] : 0)));
    require(std::isfinite(ffn_error) && ffn_error < 4e-5, "complete encrypted FFN exceeded tolerance");
    require(down.level() == plan.output_level() - 2, "FFN down projection level mismatch");
    std::cout << "PASS logN=" << logn << " degree=" << plan.harmonic_degree << " bound=" << profile.bound
              << " sampled_fit_error=" << sampled_error << " he_error_vs_fit=" << fit_error
              << " he_error_vs_silu=" << exact_error << " swiglu_error=" << product_error
              << " repeated_error=" << repeated_error << " ffn_error=" << ffn_error << " seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() << '\n';
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
