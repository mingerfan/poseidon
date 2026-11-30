#pragma once
#include "q43_p22.h"
#include "level_special_primes.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace poseidon::agent22 {
inline constexpr double pq_budget_bits = 1782.0;
// Evaluate the actual stored Q and P prefixes, including shared keys.
template <class Parameters>
double checked_key_bits(const Parameters &literal, std::size_t q, std::size_t p)
{
    if (!q || !p || q > literal.q().size())
        throw std::runtime_error("invalid public key modulus");
    double bits = 0;
    for (std::size_t i = 0; i < q; ++i) bits += std::log2(double(literal.q()[i].value()));
    for (const auto &prime : level_special_primes(literal, q, p)) bits += std::log2(double(prime.value()));
    if (!(bits < pq_budget_bits))
        throw std::runtime_error("public key exceeds the modulus budget");
    return bits;
}

template <class Key, class Parameters>
double audit_gpu_key(const Key &key, const Parameters &literal, std::size_t active_q, const char *kind)
{
    const auto &meta = key.meta;
    const double bits = checked_key_bits(literal, meta.q_count, meta.p_count);
    if (key.empty() || meta.q_count < active_q ||
        meta.decomposition_count != (meta.q_count + meta.p_count - 1) / meta.p_count)
        throw std::runtime_error("invalid GPU evaluation key layout");
    std::cout << "KEY_BUDGET kind=" << kind << " active_q=" << active_q
              << " storage_q=" << meta.q_count << " P=" << meta.p_count
              << " dnum=" << meta.decomposition_count << " log2_pq=" << bits << '\n';
    return bits;
}

template <class Profile, class Parameters>
double audit_bounded_keys(const Profile &profile, const Parameters &literal)
{
    double max_bits = 0;
    const auto audit = [&](const auto &key, std::size_t active_q, const char *kind) {
        max_bits = std::max(max_bits, audit_gpu_key(key, literal, active_q, kind));
    };
    const auto audit_table = [&](const auto &keys, const char *kind) {
        if (!keys.empty() || !keys.fields_.empty() || !keys.level_keys || keys.level_keys->empty())
            throw std::runtime_error("bounded Agent22 requires keys at each level, with no global key");
        for (const auto &[q, key] : *keys.level_keys)
        {
            if (!key)
                throw std::runtime_error("missing GPU key for a scheduled level");
            audit(*key, q, kind);
        }
    };
    audit_table(*profile.galois_keys, "rotation");
    audit_table(*profile.relin_keys, "relin");

    const auto &peak = profile.galois_keys->for_level(q_primes.size()).meta;
    const auto &low = profile.bootstrap_data.sparse_switch_to_ephemeral;
    const auto &raised = profile.bootstrap_data.sparse_switch_to_dense;
    if (peak.q_count != q_primes.size() || peak.p_count != 11 || peak.decomposition_count != 4 ||
        !low || low->meta.q_count != 2 || low->meta.p_count != 2 ||
        !raised || raised->meta.q_count != peak.q_count || raised->meta.p_count != peak.p_count)
        throw std::runtime_error("unexpected Agent22 peak or sparse-secret switching modulus");
    audit(*low, 2, "main_to_ephemeral");
    audit(*raised, peak.q_count, "ephemeral_to_main");
    std::cout << "KEY_BUDGET max_log2_pq=" << max_bits
              << " budget_bits=" << pq_budget_bits << " global_key_fallback=absent" << std::endl;
    return max_bits;
}
} // namespace poseidon::agent22
