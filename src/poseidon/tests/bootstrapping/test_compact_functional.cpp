#include "poseidon/advance/silu_bootstrap.h"
#include "poseidon/decryptor.h"
#include "poseidon/encryptor.h"
#include "poseidon/factory/poseidon_factory.h"
#include "poseidon/keygenerator.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace poseidon;

int main(int argc, char **argv) try
{
    if (argc != 3) throw std::invalid_argument("usage: test_compact_functional IDENTITY RSQRT");
    std::cout << std::unitbuf;
    SiluBootstrapPlan plan;
    plan.working_modulus_bits = 42;
    ParametersLiteral params(CKKS, 10, 9, 40, 32, 0, 0, {}, {}, sec_level_type::none);
    params.set_log_modulus(plan.modulus_bits(), {48});
    PoseidonFactory::get_instance()->set_device_type(DEVICE_SOFTWARE);
    auto context = PoseidonFactory::get_instance()->create_poseidon_context(params);
    auto evaluator = PoseidonFactory::get_instance()->create_ckks_evaluator(context);
    CKKSEncoder encoder(context);
    KeyGenerator generator(context);
    PublicKey pk;
    RelinKeys relin;
    GaloisKeys rotations;
    generator.create_public_key(pk);
    generator.create_relin_keys(relin);
    generator.create_galois_keys(rotations);
    Encryptor encryptor(context, pk);
    Decryptor decryptor(context, generator.secret_key());
    auto identity = SiluBootstrapProfile::load(argv[1]);
    auto inverse = SiluBootstrapProfile::load(argv[2]);
    if (identity.target != "identity" || inverse.target != "rsqrt")
        throw std::invalid_argument("incorrect target profiles");
    auto first = std::make_unique<PreparedSiluBootstrap>(context, encoder, plan, identity);
    PreparedSiluBootstrap rsqrt(context, encoder, plan, inverse, first.get());
    PreparedSiluBootstrap refresh(context, encoder, plan, identity, first.get());
    first.reset(); // Shared CtS must remain valid without its original owner.
    for (unsigned kind = 0; kind < 2; ++kind)
    {
        const auto &profile = kind ? inverse : identity;
        std::vector<double> input(encoder.slot_count());
        for (std::size_t j = 0; j < input.size(); ++j)
            input[j] = profile.center + .95 * profile.bound * std::sin(.13 * j);
        Plaintext plain;
        Ciphertext cipher;
        encoder.encode(input, plan.application_scale, plain);
        encryptor.encrypt(plain, cipher);
        evaluator->drop_modulus(cipher, cipher, 2);
        const unsigned repeats = kind ? 1 : 5;
        for (unsigned repeat = 0; repeat < repeats; ++repeat)
        {
            (kind ? rsqrt : refresh).evaluate(cipher, cipher, *evaluator, relin, rotations);
            if (cipher.level() != 4 || std::abs(cipher.scale() / plan.application_scale - 1) > 1e-4)
                throw std::runtime_error("functional bootstrap metadata mismatch");
            decryptor.decrypt(cipher, plain);
            std::vector<std::complex<double>> output;
            encoder.decode(plain, output);
            double error = 0;
            double relative_error = 0;
            for (std::size_t j = 0; j < input.size(); ++j)
            {
                const double expected = kind ? 1 / std::sqrt(input[j]) : input[j];
                const double difference = std::abs(output[j] - expected);
                if (!std::isfinite(difference)) throw std::runtime_error("nonfinite output");
                error = std::max(error, difference);
                relative_error = std::max(relative_error, difference / std::max(1.0, std::abs(expected)));
            }
            // The RMSNorm requirement is on x*rsqrt(v), not the unscaled
            // inverse whose magnitude is about 100 in layer zero.
            double normalized_error = 0;
            if (kind)
            {
                std::vector<double> source(input.size());
                for (std::size_t j = 0; j < input.size(); ++j) source[j] = std::sqrt(input[j]);
                encoder.encode(source, plan.application_scale, plain);
                Ciphertext original, product;
                encryptor.encrypt(plain, original);
                evaluator->drop_modulus(original, original, 4);
                evaluator->multiply_relin_dynamic(original, cipher, product, relin);
                evaluator->rescale_dynamic(product, product, plan.application_scale);
                decryptor.decrypt(product, plain);
                encoder.decode(plain, output);
                for (const auto value : output) normalized_error = std::max(normalized_error, std::abs(value - 1.0));
            }
            if ((!kind && error > 1e-5) || (kind && (relative_error > 5e-5 || normalized_error > 5e-5)))
                throw std::runtime_error("compact target exceeded normalization/identity tolerance: " + std::to_string(error));
            std::cout << "PASS target=" << profile.target << " repeat=" << repeat
                      << " max_abs_error=" << error << " relative_error=" << relative_error
                      << " normalized_error=" << normalized_error << " QP_bits=880 output_level=4\n";
        }
    }
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
