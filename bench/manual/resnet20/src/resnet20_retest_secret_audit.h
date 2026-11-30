#pragma once

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace poseidon::util
{
// Audit the generated, coefficient-form secret before it enters any key.
template <typename Moduli>
void audit_resnet20_retest_secret(
    const char *role, const std::uint64_t *data, std::size_t degree,
    const Moduli &moduli, std::size_t weight, bool balanced)
{
    if (moduli.empty() || weight == 0 || weight > degree)
        throw std::invalid_argument("ResNet20 secret audit requires 1 <= HW <= N and an RNS base");

    std::size_t positive = 0;
    std::size_t negative = 0;
    for (std::size_t i = 0; i < degree; ++i)
    {
        const auto first = data[i];
        const bool is_negative = first == moduli.front().value() - 1;
        if (first > 1 && !is_negative)
            throw std::runtime_error("ResNet20 secret audit detected non-ternary coefficients");
        positive += first == 1;
        negative += is_negative;
        for (std::size_t j = 1; j < moduli.size(); ++j)
        {
            const auto expected = is_negative ? moduli[j].value() - 1 : first;
            if (data[j * degree + i] != expected)
                throw std::runtime_error("ResNet20 secret audit detected inconsistent RNS limbs");
        }
    }
    if (positive + negative != weight || (balanced && positive != negative))
        throw std::runtime_error("ResNet20 secret audit detected an unexpected secret weight or sign distribution");

    std::cout << "RETEST_SECRET_AUDIT role=" << role << " degree=" << degree
              << " actual_HW=" << positive + negative << " limbs=" << moduli.size()
              << " nonzero=PASS ternary=PASS RNS=PASS distribution="
              << (balanced ? "balanced_fixed_weight" : "fixed_weight") << '\n';
}
} // namespace poseidon::util
