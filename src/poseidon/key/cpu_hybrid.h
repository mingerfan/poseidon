#pragma once

#include "poseidon/basics/util/ntt.h"
#include "poseidon/util/rns_tool_qp.h"
#include <algorithm>

namespace poseidon::cpu_hybrid
{
// Weight each source residue once, then share it across all Q/P targets.
// The existing converter matrices preserve the original approximate ModUp.
inline void mod_up_digit(const util::RNSToolQP &rns, util::ConstRNSIter source,
                         std::size_t digit, util::RNSIter q_out, util::RNSIter p_out,
                         MemoryPoolHandle pool)
{
    using namespace util;
    const auto &part = rns.decomp(digit);
    const auto begin = part.base_start_idx(), end = part.base_last_idx();
    const auto width = end - begin;
    const auto n = source.poly_modulus_degree();
    if (!width)
    {
        set_zero_poly(n, rns.base_q()->size(), &q_out[0][0]);
        set_zero_poly(n, rns.base_p()->size(), &p_out[0][0]);
        return;
    }
    rns.mod_up_copy_q(source, digit, q_out, pool);
    if (width == 1)
    {
        rns.mod_up_from_one_base_q(q_out, digit, pool);
        rns.mod_up_from_one_base_p(q_out, digit, p_out, pool);
        return;
    }

    const auto &p_converter = *part.obase_p_conv();
    const auto &ibase = p_converter.ibase();
    auto weighted = allocate_uint(n * width, pool);
    for (std::size_t limb = 0; limb < width; ++limb)
    {
        const auto &inv = ibase.inv_punctured_prod_mod_base_array()[limb];
        const auto &modulus = ibase.base()[limb];
        for (std::size_t i = 0; i < n; ++i)
            weighted[i * width + limb] = multiply_uint_mod(source[begin + limb][i], inv, modulus);
    }
    for (std::size_t limb = 0; limb < rns.base_q()->size(); ++limb)
    {
        if (limb >= begin && limb < end) continue;
        const auto *row = part.single_obase_q_conv_map().at(limb)->base_change_matrix_row(0);
        for (std::size_t i = 0; i < n; ++i)
            q_out[limb][i] = dot_product_mod(weighted.get() + i * width, row, width,
                                           rns.base_q()->base()[limb]);
    }
    for (std::size_t limb = 0; limb < rns.base_p()->size(); ++limb)
    {
        const auto *row = p_converter.base_change_matrix_row(limb);
        for (std::size_t i = 0; i < n; ++i)
            p_out[limb][i] = dot_product_mod(weighted.get() + i * width, row, width,
                                           rns.base_p()->base()[limb]);
    }
}

// Keep Q in NTT form, as the GPU HYBRID finalizer does. Only the centered
// P correction is transformed. Reuse the exact CPU rounding implementation:
// ModDown(0, b) = -centered(b) / P, then add a_ntt / P.
// correction must hold Q*n words, distinct from q_ntt and destination.
// q_ntt and destination may alias. P input is already in coefficient form.
inline void mod_down_ntt(const util::RNSToolQP &rns, util::ConstRNSIter q_ntt,
                         util::ConstRNSIter p_coeff, util::RNSIter destination,
                         const util::NTTTables *tables, util::RNSIter correction,
                         MemoryPoolHandle pool, std::uint64_t t = 1)
{
    using namespace util;
    const auto n = q_ntt.poly_modulus_degree();
    set_zero_poly(n, rns.base_q()->size(), &correction[0][0]);
    rns.mod_down_centered(correction, p_coeff, correction, pool, t);
    for (std::size_t limb = 0; limb < rns.base_q()->size(); ++limb)
    {
        const auto &qi = rns.base_q()->base()[limb];
        ntt_negacyclic_harvey(correction[limb], tables[limb]);
        MultiplyUIntModOperand inv_p;
        inv_p.set(rns.p_inv_mod_qi()[limb].operand, qi);
        for (std::size_t i = 0; i < n; ++i)
            destination[limb][i] = add_uint_mod(
                multiply_uint_mod(q_ntt[limb][i], inv_p, qi), correction[limb][i], qi);
    }
}
} // namespace poseidon::cpu_hybrid
