#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace poseidon::agent22
{
// The pinned Q43 chain can afford one digit through Q28 under its 1782-bit budget.
inline constexpr int q43_single_digit_max_q = 28;

// A local special basis begins with the original P primes. A larger basis borrows
// the next primes after this key's stored Q prefix; they are absent from active Q.
template <class Parameters>
auto level_special_primes(const Parameters &global, std::size_t q, std::size_t p)
{
    const auto &chain = global.q();
    auto primes = global.p();
    if (!q || q > chain.size() || !p || p > primes.size() + (chain.size() - q))
        throw std::invalid_argument("invalid local key-switch basis");
    primes.resize(std::min(p, primes.size()));
    const auto extra = p - primes.size();
    primes.insert(primes.end(), chain.begin() + q, chain.begin() + q + extra);
    return primes;
}
} // namespace poseidon::agent22
