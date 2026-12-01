#include "poseidon/basics/util/rlwe.h"
#include "poseidon/poseidon_context.h"
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try
{
    using namespace poseidon;
    for (unsigned h : {0u, 32u, 192u, 1024u})
    {
        ParametersLiteral params(CKKS,10,9,40,h,0,0,{},{},sec_level_type::none);
        params.set_log_modulus({42,40},{48});
        PoseidonContext context(params,false);
        auto data = context.crt_context()->first_context_data();
        const auto &moduli = data->coeff_modulus();
        std::vector<std::uint64_t> coefficients(1024 * moduli.size(), 7);
        for (unsigned trial = 0; trial < 64; ++trial)
        {
            std::fill(coefficients.begin(), coefficients.end(), 7);
            util::sample_poly_ternary_with_hamming(context.random_generator()->create(), context,
                data->parms().parms_id(), coefficients.data());
            unsigned count = 0;
            for (std::size_t i = 0; i < 1024; ++i)
            {
                const auto value = coefficients[i];
                if (value != 0 && value != 1 && value != moduli[0].value() - 1)
                    throw std::runtime_error("non-ternary coefficient");
                count += value != 0;
                for (std::size_t j = 1; j < moduli.size(); ++j)
                {
                    const auto expected = value == 0 ? 0 : value == 1 ? 1 : moduli[j].value()-1;
                    if (coefficients[j*1024+i] != expected)
                        throw std::runtime_error("inconsistent RNS coefficient");
                }
            }
            if (count != h) throw std::runtime_error("incorrect exact Hamming weight");
        }
    }
    ParametersLiteral bad(CKKS,10,9,40,1025,0,0,{},{},sec_level_type::none);
    bad.set_log_modulus({42},{48});
    PoseidonContext context(bad,false);
    std::vector<std::uint64_t> coefficients(1024);
    bool rejected = false;
    try { util::sample_poly_ternary_with_hamming(context.random_generator()->create(), context,
        context.crt_context()->first_parms_id(), coefficients.data()); }
    catch (const std::invalid_argument &) { rejected = true; }
    if (!rejected) throw std::runtime_error("out-of-range Hamming weight was not rejected");
    std::cout << "PASS exact_sparse_weight dirty_buffer full_density RNS_consistency range_rejection\n";
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
