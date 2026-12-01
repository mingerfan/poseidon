#pragma once

#include "poseidon/basics/modulus.h"
#include "poseidon/basics/util/uintarith.h"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace poseidon::util
{
// Shortest configured P prefix covering the balanced Q digits. The optional
// lower-level envelope is used only by the fixed-dnum, nonincreasing-P policy.
// Integer products avoid a rounding-dependent parameter plan near boundaries.
inline std::size_t hybrid_p_count(const std::vector<Modulus> &q,
                                  const std::vector<Modulus> &p,
                                  std::size_t dnum, bool include_lower_levels = false)
{
    if (q.empty() || p.empty() || !dnum)
        throw std::invalid_argument("HYBRID planning requires Q, P and positive dnum");
    const auto width = std::max(q.size(), p.size()) + 1;
    std::vector<std::uint64_t> largest(width, 0), product(width, 0), tmp(width, 0);
    for (auto remaining = include_lower_levels ? std::size_t{1} : q.size();
         remaining <= q.size(); ++remaining)
        for (std::size_t digit = 0; digit < dnum; ++digit)
        {
            std::fill(product.begin(), product.end(), 0);
            product[0] = 1;
            const auto begin = digit * (remaining / dnum) + std::min(digit, remaining % dnum);
            const auto end = begin + remaining / dnum + (digit < remaining % dnum);
            for (auto i = begin; i < end; ++i)
            {
                multiply_uint(product.data(), width, q[i].value(), width, tmp.data());
                product.swap(tmp);
            }
            if (compare_uint(product.data(), largest.data(), width) > 0) largest = product;
        }
    std::fill(product.begin(), product.end(), 0);
    product[0] = 1;
    for (std::size_t count = 1; count <= p.size(); ++count)
    {
        multiply_uint(product.data(), width, p[count - 1].value(), width, tmp.data());
        product.swap(tmp);
        if (count >= (q.size() + dnum - 1) / dnum &&
            compare_uint(product.data(), largest.data(), width) >= 0)
            return count;
    }
    throw std::invalid_argument("P chain is too small for HYBRID partition");
}
} // namespace poseidon::util
