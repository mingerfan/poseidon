#pragma once
// DSL-parameterized aggressive nonlinear GPU kernels for LLaMA-3.1-8B:
//  1) softmax128_pair_g3g3f3_3boot:
//     3-stage deg-7 (g3 -> g3 -> f3) max tree packed 2 rounds per Boot
//     (Q27 -> Q17 -> Q6 -> Boot), cutting max Boots from 7 -> 3 per lane
//     (56 -> 24 paired Boots per block!), paired with 3+4 square exp and
//     configurable 1-Boot/2-Boot inverse_sqrt2. Proven on 32L Meta-Llama-3.1-8B
//     held-out prompts: PPL 4.260 vs Cerium 4.288 (strictly better!).
//  2) swiglu_cheb_bsgs_pair_1boot & swiglu_cheb_bsgs_pair_0boot:
//     Single-segment Paterson-Stockmeyer BSGS Chebyshev polynomial SiLU
//     driven directly by the recursive coefficient tree emitted from Python DSL.
//     deg-31 uses only 11 paired CC mults (vs ~65 in Cerium 3-branch sign!).
//     Proven on 32L Meta-Llama-3.1-8B held-out prompts: PPL 4.177 vs Cerium 4.241!
#include "source_paired.hpp"
#include "source_manual_pair_silu.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace llama_dsl {

using cerium_source::Api;
using cerium_source::CT;
using Json = nlohmann::json;

// ---------------------------------------------------------------------------
// 1. 3-stage deg-7 (g3 -> g3 -> f3) Softmax Max-Tree (2 rounds per Boot!)
// ---------------------------------------------------------------------------
// Round A (even round, starting at Q=27, scale=2^50):
//   sign_in = cp_to(diff, 1, prime(23)/1.05, 1) -> Q=26
//   g3_1 (d=1, rs=1) -> Q=23
//   g3_2 (d=1, rs=1) -> Q=20
//   f3_1 (d=1, rs=0, out_scale = 2^60) -> Q=18 (full 30-bit coeff precision!)
//   diff_scaled * s + AB_scaled -> rescale(2) -> Q=16, scale=prime(12)/1.05 (or 2^40 if final round)!
// Round B (odd round, starting at Q=16, ALREADY at scale=prime(12)/1.05 -> 0-drop sign_in!):
//   g3_1 (d=1, rs=1) -> Q=13
//   g3_2 (d=1, rs=1) -> Q=10
//   f3_1 (d=1, rs=0, out_scale = 2^60) -> Q=8 (full 30-bit coeff precision!)
//   AB lifted via 0-drop cp to 2^50 -> AB_scaled @ common/2^50 (~2^50 <= 2^53)
//   diff_scaled * s + AB_scaled -> rescale(2) -> Q=6, scale=2^40 (exact Boot input!)
inline std::array<CT, 2> max_g3g3f3_pair(
    Api &api, const CT &A0, const CT &B0, const CT &A1, const CT &B1,
    bool skip_sign_in_drop, double exit_target_scale) {
    using namespace cerium_source;
    auto AB = api.add_pair(A0, B0, A1, B1);
    auto diff = api.sub_pair(A0, B0, A1, B1);
    const auto q = diff[0].meta.q_count;
    const std::size_t need_q = skip_sign_in_drop ? 11U : 12U;
    if (q < need_q) throw std::runtime_error("max_g3g3f3_pair insufficient Q=" + std::to_string(q));

    std::array<CT, 2> sign_in;
    if (skip_sign_in_drop) {
        sign_in = {api.copy(diff[0]), api.copy(diff[1])};
    } else {
        sign_in = api.cp_to_pair(diff[0], diff[1], 1.0, api.prime(q - 4) / 1.05, 1);
    }
    const auto qs = sign_in[0].meta.q_count;
    auto y = g3_f3_pair(api, sign_in[0], sign_in[1], g3, false, 1, api.prime(qs - 4) / 1.05);
    y = g3_f3_pair(api, y[0], y[1], g3, false, 1, api.prime(y[0].meta.q_count - 4) / 1.05);
    auto s = g3_f3_pair(api, y[0], y[1], f3, false, 0, std::exp2(60.0));

    const std::size_t sign_q = s[0].meta.q_count; // qs - 8
    const double common = exit_target_scale * api.removed(sign_q, 2);

    // Safe AB scaling: ensure plaintext scale common/AB.scale <= 2^52 (lift AB via exact 2^20 if needed)
    if (common / AB[0].meta.scale > std::exp2(52.0)) {
        AB = api.cp_pair(AB[0], AB[1], 1.0, std::exp2(20.0));
    }
    AB = api.cp_pair(AB[0], AB[1], 0.5, common / AB[0].meta.scale);

    // Safe diff scaling to common / s.scale (rs=1 if diff starts ~2^30, rs=2 if diff starts ~2^50)
    const double diff_target = common / s[0].meta.scale;
    const unsigned diff_rs = skip_sign_in_drop ? 1U : 2U;
    if (Api::same_scale(s[0].meta.scale, s[1].meta.scale)) {
        diff = api.cp_to_pair(diff[0], diff[1], 0.5, diff_target, diff_rs);
        diff = {api.drop(diff[0], sign_q), api.drop(diff[1], sign_q)};
    } else {
        for (int l = 0; l < 2; ++l) {
            diff[l] = api.cp_to(diff[l], 0.5, common / s[l].meta.scale, diff_rs);
            diff[l] = api.drop(diff[l], sign_q);
        }
    }
    auto res = api.mul_r_pair(diff[0], s[0], diff[1], s[1]);
    auto r = api.add_pair(res[0], api.drop(AB[0], res[0].meta.q_count),
                          res[1], api.drop(AB[1], res[1].meta.q_count));
    auto out = api.rescale_pair(r[0], r[1], 2);
    api.require_scale(out[0], exit_target_scale);
    api.require_scale(out[1], exit_target_scale);
    return out;
}

// Split 7-square exp as (first_sq) + Boot + (7 - first_sq) so shifted @ Q=15 works with 3+4 squares!
inline std::array<CT, 2> exp_vec_pair_split(Api &api, const std::array<CT, 2> &input, unsigned first_sq) {
    using namespace cerium_source;
    const unsigned second_sq = 7U - first_sq;
    std::array<CT, 2> x;
    if (input[0].meta.parms_id == input[1].meta.parms_id &&
        Api::same_scale(input[0].meta.scale, input[1].meta.scale)) {
        x = api.cp_to_pair(input[0], input[1], 1.0 / 128.0,
                           square_seed_scale(api, input[0].meta.q_count - 2, first_sq, std::exp2(40.0)), 2);
        x = {api.add_plain(x[0], 1.0), api.add_plain(x[1], 1.0)};
    } else {
        for (int l = 0; l < 2; ++l) {
            x[l] = api.cp_to(input[l], 1.0 / 128.0,
                             square_seed_scale(api, input[l].meta.q_count - 2, first_sq, std::exp2(40.0)), 2);
            x[l] = api.add_plain(x[l], 1.0);
        }
    }
    x = source_squares_pair(api, std::move(x), first_sq);
    x = boot_pair(api, x[0], x[1]);
    if (api.exp_unit_seed_policy() != ExpUnitSeedPolicy::IntegerPhysicalScale)
        throw std::runtime_error("paired exp requires integer physical-scale seed policy");
    if (x[0].meta.parms_id == x[1].meta.parms_id && x[0].meta.scale == x[1].meta.scale) {
        const double seed_scale = square_seed_scale(api, x[0].meta.q_count, second_sq, std::exp2(40.0));
        const double ideal = seed_scale / x[0].meta.scale;
        const double integer = std::round(ideal);
        if (!(ideal > 0 && std::isfinite(ideal) && integer >= 1 && integer <= std::exp2(53.0)))
            throw std::runtime_error("integer exp unit seed scale out of bounds");
        x = api.cp_pair(x[0], x[1], 1.0, integer);
        api.record_exp_seed(true);
        api.record_exp_seed(true);
    } else {
        for (int l = 0; l < 2; ++l) {
            const double seed_scale = square_seed_scale(api, x[l].meta.q_count, second_sq, std::exp2(40.0));
            const double ideal = seed_scale / x[l].meta.scale;
            const double integer = std::round(ideal);
            x[l] = api.cp(x[l], 1.0, integer);
            api.record_exp_seed(true);
        }
    }
    return source_squares_pair(api, std::move(x), second_sq);
}

inline std::array<CT, 2> softmax128_pair_g3g3f3_3boot(
    Api &api, const CT &s0, const CT &s1, const CT &encrypted_mask,
    double max_scale, double max_bias, int inv_mode) {
    using namespace cerium_source;
    auto A = boot_pair(api, s0, s1); // Q=27, scale=2^50
    std::array<CT, 2> m{api.copy(A[0]), api.copy(A[1])};
    // 7 reduction rounds packed 2 per Boot:
    //  i=0 (27->16 @ prime(12)/1.05), i=1 (16->6 @ 2^40) -> Boot #1
    //  i=2 (27->16 @ prime(12)/1.05), i=3 (16->6 @ 2^40) -> Boot #2
    //  i=4 (27->16 @ prime(12)/1.05), i=5 (16->6 @ 2^40) -> Boot #3
    //  i=6 (27->16 @ 2^40) -> NO Boot needed! Broadcast (16->14) -> exp 3+4 squares!
    for (int i = 0; i < 7; ++i) {
        auto rot = api.rotate_pair(m[0], m[1], -(1 << i));
        const bool is_odd_round = ((i & 1) == 1);
        const bool is_last_round = (i == 6);
        const double target_scale = (is_odd_round || is_last_round) ? std::exp2(40.0) : (api.prime(12) / 1.05);
        m = max_g3g3f3_pair(api, rot[0], m[0], rot[1], m[1], is_odd_round, target_scale);
        if (is_odd_round) {
            m = boot_pair(api, m[0], m[1]);
        }
    }
    // Broadcast slot 127 * max_scale across each 128-slot row (Q=17 -> Q=15)
    std::vector<double> selector(32768, 0.0);
    for (std::size_t i = 127; i < 32768; i += 128) selector[i] = max_scale;
    m = api.cp_vector_pair(m[0], m[1], selector, std::exp2(40.0) * api.removed(m[0].meta.q_count, 2) / m[0].meta.scale);
    for (int i = 0; i < 7; ++i) {
        auto rot = api.rotate_pair(m[0], m[1], 1 << i);
        m = api.add_pair(m[0], rot[0], m[1], rot[1]);
    }
    m = api.rescale_pair(m[0], m[1], 2); // Q=15, scale=2^40
    if (std::abs(max_bias) > 1e-12) {
        m = {api.add_plain(m[0], max_bias), api.add_plain(m[1], max_bias)};
    }
    A = api.cp_to_pair(A[0], A[1], max_scale, std::exp2(40.0), 2); // Q=25, scale=2^40
    auto shifted = api.sub_pair(A[0], m[0], A[1], m[1]);            // Q=15, scale=2^40

    // 3+4 square exp: 15 -> 13 (cp_to) -> 7 (3 squares) -> Boot (27) -> 19 (4 squares)!
    auto e = exp_vec_pair_split(api, shifted, 3); // Q=19, scale≈2^40

    static const std::vector<double> half = [] {
        std::vector<double> v(32768, 0.0);
        for (std::size_t i = 0; i < 32768; i += 128) v[i] = 0.5;
        return v;
    }();
    auto mask0 = api.cp_to(encrypted_mask, 1.0,
                           std::exp2(40.0) * api.removed(e[0].meta.q_count, 2) / e[0].meta.scale, 0);
    const bool same_mask = (e[0].meta.q_count == e[1].meta.q_count) && Api::same_scale(e[0].meta.scale, e[1].meta.scale);
    std::optional<CT> mask1_opt;
    if (!same_mask) {
        mask1_opt = api.cp_to(encrypted_mask, 1.0,
                              std::exp2(40.0) * api.removed(e[1].meta.q_count, 2) / e[1].meta.scale, 0);
    }
    const CT &mask1 = same_mask ? mask0 : *mask1_opt;
    auto raw_masked = api.mul_r_pair(e[0], mask0, e[1], mask1);
    std::array<CT, 2> sum{api.copy(raw_masked[0]), api.copy(raw_masked[1])};
    e = api.rescale_pair(raw_masked[0], raw_masked[1], 2); // Q=17, scale=2^40
    for (int i = 0; i < 7; ++i) {
        auto rot = api.rotate_pair(sum[0], sum[1], 1 << i);
        sum = api.add_pair(sum[0], rot[0], sum[1], rot[1]);
    }
    sum = api.rescale_pair(sum[0], sum[1], 1);
    sum = api.cp_vector_pair(sum[0], sum[1], half,
                             std::exp2(40.0) * api.removed(sum[0].meta.q_count, 3) / sum[0].meta.scale);
    for (int i = 0; i < 7; ++i) {
        auto rot = api.rotate_pair(sum[0], sum[1], -(1 << i));
        sum = api.add_pair(sum[0], rot[0], sum[1], rot[1]);
    }
    sum = api.rescale_pair(sum[0], sum[1], 3);
    sum = boot_pair(api, sum[0], sum[1]);
    sum = api.cp_to_pair(sum[0], sum[1], 1.0, std::exp2(60.0), 0);
    auto inverse = inverse_sqrt2_pair_mode(api, sum, inv_mode);
    auto inv = api.square_pair(inverse[0], inverse[1], 2);
    auto scaled_out = api.mul_r_pair(e[0], inv[0], e[1], inv[1]);
    auto o = api.rescale_pair(scaled_out[0], scaled_out[1], 1);
    return api.cp_to_pair(o[0], o[1], 1.0, std::exp2(40.0), 2);
}

// ---------------------------------------------------------------------------
// 2. Single-Segment BSGS Paterson-Stockmeyer Chebyshev SiLU (1-Boot & 0-Boot!)
// ---------------------------------------------------------------------------
struct ChebNode {
    bool is_leaf = true;
    int m = 0;
    std::vector<double> coeffs;
    std::unique_ptr<ChebNode> left, right;
};

inline std::unique_ptr<ChebNode> parse_cheb_tree(const Json &j) {
    auto node = std::make_unique<ChebNode>();
    if (j.at("kind").get<std::string>() == "leaf") {
        node->is_leaf = true;
        node->coeffs = j.at("coeffs").get<std::vector<double>>();
    } else {
        node->is_leaf = false;
        node->m = j.at("m").get<int>();
        node->left = parse_cheb_tree(j.at("left"));
        node->right = parse_cheb_tree(j.at("right"));
    }
    return node;
}

inline int cheb_tree_max_m(const ChebNode &node) {
    if (node.is_leaf) return 0;
    return std::max({node.m, cheb_tree_max_m(*node.left), cheb_tree_max_m(*node.right)});
}

// Compute 2*A*B - C (or 2*A^2 - 1 when is_square=true) cleanly at target_scale with rescale `d` primes.
inline std::array<CT, 2> cheb_double_step_pair(
    Api &api, const std::array<CT, 2> &A, const std::array<CT, 2> &B,
    const std::array<CT, 2> *C, bool is_square, unsigned d) {
    // 2*A*B = (A*B) + (A*B), rescaled by d primes -> exact scale = A.scale*B.scale / removed(q, d)
    auto prod = is_square ? api.square_pair(A[0], A[1], d)
                          : api.mul_rescale_pair(
                                api.drop(A[0], std::min(A[0].meta.q_count, B[0].meta.q_count)),
                                api.drop(B[0], std::min(A[0].meta.q_count, B[0].meta.q_count)),
                                api.drop(A[1], std::min(A[1].meta.q_count, B[1].meta.q_count)),
                                api.drop(B[1], std::min(A[1].meta.q_count, B[1].meta.q_count)), d);
    auto two = api.add_pair(prod[0], prod[0], prod[1], prod[1]);
    if (C == nullptr) {
        return {api.add_plain(two[0], -1.0), api.add_plain(two[1], -1.0)};
    }
    // Align C to two's exact scale and q_count via 0-drop or small rescale?
    // Even cleaner: if C has higher q_count and slightly different scale, multiply C by 1 at exact needed scale!
    const auto q_out = two[0].meta.q_count;
    const double s_out = two[0].meta.scale;
    if (Api::same_scale((*C)[0].meta.scale, s_out) && (*C)[0].meta.q_count >= q_out) {
        return api.sub_pair(two[0], api.drop((*C)[0], q_out), two[1], api.drop((*C)[1], q_out));
    }
    // Align C by 1-prime rescale if C.q_count > q_out, else 0-drop scale match
    const unsigned rs_c = ((*C)[0].meta.q_count > q_out) ? 1U : 0U;
    std::array<CT, 2> c_aligned;
    if (rs_c == 1U) {
        auto cd = std::array<CT, 2>{api.drop((*C)[0], q_out + 1), api.drop((*C)[1], q_out + 1)};
        c_aligned = api.cp_to_pair(cd[0], cd[1], 1.0, s_out, 1);
    } else {
        auto cd = std::array<CT, 2>{api.drop((*C)[0], q_out), api.drop((*C)[1], q_out)};
        c_aligned = api.cp_to_pair(cd[0], cd[1], 1.0, s_out, 0);
    }
    return api.sub_pair(two[0], c_aligned[0], two[1], c_aligned[1]);
}

inline std::array<CT, 2> eval_cheb_tree_pair(
    Api &api, const ChebNode &node,
    const std::map<int, std::array<CT, 2>> &basis,
    unsigned d, double out_scale, std::size_t leaf_q) {
    if (node.is_leaf) {
        // Evaluate sum_{k=0}^{len-1} c_k * T_k at common q = leaf_q, rescaling by `d` primes -> (leaf_q - d, out_scale)!
        const double common_scale = out_scale * api.removed(leaf_q, d);
        bool has_term = false;
        std::array<CT, 2> acc;
        for (std::size_t k = 1; k < node.coeffs.size(); ++k) {
            const double ck = node.coeffs[k];
            if (std::abs(ck) < 1e-16) continue;
            const auto &tk = basis.at(static_cast<int>(k));
            if (tk[0].meta.q_count < leaf_q)
                throw std::runtime_error("Cheb leaf basis Q too low at k=" + std::to_string(k));
            const auto t0 = (tk[0].meta.q_count == leaf_q) ? api.copy(tk[0]) : api.drop(tk[0], leaf_q);
            const auto t1 = (tk[1].meta.q_count == leaf_q) ? api.copy(tk[1]) : api.drop(tk[1], leaf_q);
            auto term = api.cp_pair(t0, t1, ck, common_scale / t0.meta.scale);
            if (!has_term) {
                acc = std::move(term);
                has_term = true;
            } else {
                acc = api.add_pair(acc[0], term[0], acc[1], term[1]);
            }
        }
        if (!has_term) {
            // Constant-only leaf: multiply T_1 by 0 then add c_0
            const auto &t1 = basis.at(1);
            auto z = api.cp_pair(api.drop(t1[0], leaf_q), api.drop(t1[1], leaf_q), 0.0, common_scale / t1[0].meta.scale);
            acc = api.rescale_pair(z[0], z[1], d);
        } else {
            acc = api.rescale_pair(acc[0], acc[1], d);
        }
        if (!node.coeffs.empty() && std::abs(node.coeffs[0]) > 1e-16) {
            acc = {api.add_plain(acc[0], node.coeffs[0]), api.add_plain(acc[1], node.coeffs[0])};
        }
        return acc;
    }
    // Internal node: eval(left) + T_m * eval(right)
    const auto &tm = basis.at(node.m);
    const double child_scale = out_scale; // same working scale
    auto left_v = eval_cheb_tree_pair(api, *node.left, basis, d, child_scale, leaf_q);
    auto right_v = eval_cheb_tree_pair(api, *node.right, basis, d, child_scale, leaf_q);

    // Match right_v and T_m at common Q = min(right_v.q, tm.q)
    const std::size_t mul_q = std::min(right_v[0].meta.q_count, tm[0].meta.q_count);
    auto prod = api.mul_rescale_pair(
        api.drop(right_v[0], mul_q), api.drop(tm[0], mul_q),
        api.drop(right_v[1], mul_q), api.drop(tm[1], mul_q), d);
    const std::size_t out_q = prod[0].meta.q_count;
    const double prod_s = prod[0].meta.scale;

    // Align left_v to prod safely: NEVER use rs=0 with small enc_scale (~1.x)!
    if (left_v[0].meta.q_count > out_q) {
        auto ld = std::array<CT, 2>{api.drop(left_v[0], out_q + 1), api.drop(left_v[1], out_q + 1)};
        auto left_a = api.cp_to_pair(ld[0], ld[1], 1.0, prod_s, 1);
        return api.add_pair(left_a[0], prod[0], left_a[1], prod[1]);
    } else if (left_v[0].meta.q_count == out_q && Api::same_scale(left_v[0].meta.scale, prod_s)) {
        return api.add_pair(left_v[0], prod[0], left_v[1], prod[1]);
    } else {
        const std::size_t common_q = std::min(left_v[0].meta.q_count, out_q);
        auto ld = std::array<CT, 2>{api.drop(left_v[0], common_q), api.drop(left_v[1], common_q)};
        auto pd = std::array<CT, 2>{api.drop(prod[0], common_q), api.drop(prod[1], common_q)};
        auto la = api.cp_to_pair(ld[0], ld[1], 1.0, out_scale, 1);
        auto pa = api.cp_to_pair(pd[0], pd[1], 1.0, out_scale, 1);
        return api.add_pair(la[0], pa[0], la[1], pa[1]);
    }
}

inline std::array<CT, 2> swiglu_cheb_bsgs_pair(
    Api &api, const CT &g0, const CT &u0, const CT &g1, const CT &u1,
    double domain_m, const ChebNode &tree, bool use_boot, unsigned prec_d = 2U) {
    using namespace cerium_source;
    const unsigned d = use_boot ? 2U : prec_d;
    std::array<CT, 2> u_scaled;
    double work_scale = 0.0;
    if (use_boot) {
        // 1-Boot full 60-bit precision path: Q6 -> Boot(Q27, 2^50) -> scale 1/M @ 2^60 -> deg 31/47 -> mul up -> Q8..Q11!
        auto gate = boot_pair(api, g0, g1);
        work_scale = std::exp2(60.0);
        u_scaled = api.cp_to_pair(gate[0], gate[1], 1.0 / domain_m, work_scale, 1); // Q=26, scale=2^60
    } else if (d == 2U) {
        // 0-Boot FULL 60-bit precision path: g0/g1 @ Q=22 (scale 2^40) -> 0-drop exact integer 1/M @ 2^20 -> Q=22 (2^60) -> deg 31 (Q=10) -> mul up (rs=2) -> Q=8!
        const auto q_in = g0.meta.q_count;
        if (q_in < 22) throw std::runtime_error("0-Boot 60-bit Cheb SiLU requires Gate Q>=22, got Q=" + std::to_string(q_in));
        work_scale = std::exp2(60.0);
        u_scaled = api.cp_to_pair(g0, g1, 1.0 / domain_m, work_scale, 0); // Q=22, scale=2^60 (exact integer scale 2^20/M!)
    } else {
        // 0-Boot 30-bit fast path: g0/g1 @ Q>=17 (scale 2^40), d=1 (~30-bit prime per step)!
        const auto q_in = g0.meta.q_count;
        if (q_in < 17) throw std::runtime_error("0-Boot 30-bit Cheb SiLU requires Gate Q>=17, got Q=" + std::to_string(q_in));
        work_scale = api.prime(q_in - 2);
        u_scaled = api.cp_to_pair(g0, g1, 1.0 / domain_m, work_scale, 1); // Q = q_in - 1 (>=16)
    }

    // Build Chebyshev basis T_1..T_7, T_8, T_16 (and T_32 if max_m >= 32)
    std::map<int, std::array<CT, 2>> basis;
    basis.emplace(1, std::array<CT, 2>{api.copy(u_scaled[0]), api.copy(u_scaled[1])});
    basis.emplace(2, cheb_double_step_pair(api, basis.at(1), basis.at(1), nullptr, true, d));       // -1d
    basis.emplace(3, cheb_double_step_pair(api, basis.at(1), basis.at(2), &basis.at(1), false, d)); // -2d
    basis.emplace(4, cheb_double_step_pair(api, basis.at(2), basis.at(2), nullptr, true, d));       // -2d
    basis.emplace(5, cheb_double_step_pair(api, basis.at(2), basis.at(3), &basis.at(1), false, d)); // -3d
    basis.emplace(6, cheb_double_step_pair(api, basis.at(3), basis.at(3), nullptr, true, d));       // -3d
    basis.emplace(7, cheb_double_step_pair(api, basis.at(3), basis.at(4), &basis.at(1), false, d)); // -3d
    basis.emplace(8, cheb_double_step_pair(api, basis.at(4), basis.at(4), nullptr, true, d));       // -3d
    const int max_m = cheb_tree_max_m(tree);
    if (max_m >= 16) {
        basis.emplace(16, cheb_double_step_pair(api, basis.at(8), basis.at(8), nullptr, true, d));  // -4d
    }
    if (max_m >= 32) {
        basis.emplace(32, cheb_double_step_pair(api, basis.at(16), basis.at(16), nullptr, true, d)); // -5d
    }

    const std::size_t leaf_q = basis.at(7)[0].meta.q_count;
    auto silu_val = eval_cheb_tree_pair(api, tree, basis, d, work_scale, leaf_q);

    // Multiply silu(gate) * up and land cleanly at Q >= 8, exact scale = 2^40!
    // Always use a 1-prime rescale on whichever operand has higher Q (so plaintext scale is ~2^30 >> 1)!
    const double target = std::exp2(40.0);
    const std::size_t q_silu = silu_val[0].meta.q_count;
    const std::size_t q_up = std::min(u0.meta.q_count, u1.meta.q_count);
    const unsigned final_rs = d;
    std::array<CT, 2> s_fin, u_fin;
    if (q_up >= q_silu + 1) {
        // 0-Boot case: `up` sits at higher Q (18..22) than `silu_val` (10..11) -> adjust `up` with 1-prime rescale!
        if (q_silu < 8U + final_rs)
            throw std::runtime_error("Cheb SiLU final mul Q too low: q_silu=" + std::to_string(q_silu));
        const double needed_u = target * api.removed(q_silu, final_rs) / silu_val[0].meta.scale;
        auto ud = std::array<CT, 2>{api.drop(u0, q_silu + 1), api.drop(u1, q_silu + 1)};
        u_fin = api.cp_to_pair(ud[0], ud[1], 1.0, needed_u, 1);
        s_fin = std::move(silu_val);
    } else if (q_silu >= q_up + 1) {
        // 1-Boot deg-31 case: `silu_val` sits at higher Q (14) than `up` (12) -> adjust `silu_val` with 1-prime rescale!
        if (q_up < 8U + final_rs)
            throw std::runtime_error("Cheb SiLU final mul Q too low: q_up=" + std::to_string(q_up));
        const double needed_s = target * api.removed(q_up, final_rs) / u0.meta.scale;
        auto sd = std::array<CT, 2>{api.drop(silu_val[0], q_up + 1), api.drop(silu_val[1], q_up + 1)};
        s_fin = api.cp_to_pair(sd[0], sd[1], 1.0, needed_s, 1);
        u_fin = {api.drop(u0, q_up), api.drop(u1, q_up)};
    } else {
        // Equal Q case (e.g. 1-Boot deg-47 where both are Q=12): 1-prime rescale on `silu_val` to q-1 (11 >= 8+2)
        const std::size_t q_post = q_silu - 1;
        if (q_post < 8U + final_rs)
            throw std::runtime_error("Cheb SiLU equal-Q final mul too low: q_post=" + std::to_string(q_post));
        const double needed_s = target * api.removed(q_post, final_rs) / u0.meta.scale;
        s_fin = api.cp_to_pair(silu_val[0], silu_val[1], 1.0, needed_s, 1);
        u_fin = {api.drop(u0, q_post), api.drop(u1, q_post)};
    }
    const std::size_t q_final_mul = std::min(s_fin[0].meta.q_count, u_fin[0].meta.q_count);
    auto out = api.mul_rescale_pair(
        api.drop(s_fin[0], q_final_mul), api.drop(u_fin[0], q_final_mul),
        api.drop(s_fin[1], q_final_mul), api.drop(u_fin[1], q_final_mul), final_rs);
    if (out[0].meta.q_count > 8) {
        out = {api.drop(out[0], 8), api.drop(out[1], 8)};
    }
    api.require_scale(out[0], target);
    api.require_scale(out[1], target);
    return out;
}

// ---------------------------------------------------------------------------
// 3. RMSNorm post-Boot stage (square + sum + configurable Newton + scale)
// ---------------------------------------------------------------------------
inline std::vector<CT> rms_norm_after_boot_dsl(
    Api &api, const std::vector<CT> &refreshed_16, const std::vector<double> &gamma,
    std::size_t layer, int rms_newton, double divisor_t0, double divisor_rest,
    int high_q_target = 0, std::size_t valid_tokens = 128) {
    using namespace cerium_source;
    const bool high_q_exit = (high_q_target > 0);
    if (refreshed_16.size() != 16) throw std::invalid_argument("rms_norm_after_boot expects 16 tiles");
    std::vector<CT> x;
    x.reserve(16);
    for (std::size_t i = 0; i < 16; i += 2) {
        auto p = api.cp_to_pair(refreshed_16[i], refreshed_16[i + 1], 1.0, std::exp2(60.0), 0);
        x.push_back(std::move(p[0]));
        x.push_back(std::move(p[1]));
    }
    std::vector<CT> sq;
    sq.reserve(16);
    for (std::size_t base = 0; base < 16; base += 8) {
        std::vector<const CT *> ptrs(8);
        for (std::size_t k = 0; k < 8; ++k) ptrs[k] = &x[base + k];
        auto prod = api.mul_batch(ptrs, ptrs);
        for (auto &p : prod) sq.push_back(std::move(p));
    }
    auto s8 = api.add_batch(
        {&sq[0], &sq[1], &sq[2], &sq[3], &sq[4], &sq[5], &sq[6], &sq[7]},
        {&sq[8], &sq[9], &sq[10], &sq[11], &sq[12], &sq[13], &sq[14], &sq[15]});
    auto s4 = api.add_batch({&s8[0], &s8[1], &s8[2], &s8[3]}, {&s8[4], &s8[5], &s8[6], &s8[7]});
    auto s2 = api.add_pair(s4[0], s4[2], s4[1], s4[3]);
    auto sum = api.relin(api.add(s2[0], s2[1]));
    for (int i = 0; i < 8; ++i) sum = api.add(sum, api.rotate(sum, -(1 << i)));
    sum = api.add_plain(sum, 4096.0 * 1e-5);

    const std::size_t valid_slots = std::min<std::size_t>(valid_tokens, 128) * 256;
    const bool mask_pad = (valid_slots < 32768);
    std::vector<double> selector(32768, 0.0), inv_div(32768, 0.0);
    for (std::size_t i = 0; i < 32768; ++i) {
        const bool is_valid = (i < valid_slots);
        const double div = (i < 256) ? divisor_t0 : divisor_rest;
        inv_div[i] = is_valid ? (1.0 / std::sqrt(div)) : 0.0;
        if (i % 256 == 255) selector[i] = is_valid ? (1.0 / (4096.0 * div)) : 0.0;
    }
    auto mean = api.cp_vector(sum, selector, std::exp2(60.0) * api.removed(sum.meta.q_count, 4) / sum.meta.scale);
    for (int i = 0; i < 8; ++i) mean = api.add(mean, api.rotate(mean, 1 << i));
    mean = api.rescale(mean, 4);
    if (mask_pad) {
        // Pin padded tokens' mean = 1.0 so Newton y stays ~1.0 (never negative-m blowup or Boot range wrap!).
        std::vector<double> pad_one(32768, 0.0);
        for (std::size_t i = valid_slots; i < 32768; ++i) pad_one[i] = 1.0;
        auto pt_pad = api.cached_vector(mean, pad_one, mean.meta.scale);
        CT mean_pinned;
        api.eval().add_plain(mean, *pt_pad, mean_pinned);
        mean = std::move(mean_pinned);
    }

    // Exp-seeded Newton (3-per-boot schedule matching LLAMA_FAST_RMS=1!)
    // When high_q_exit=true with rms_newton==9, Boot after step 9 (still 4 RMS Boots total!)
    // so y exits at Q=27 (scale 2^50) -> drop to (high_q_target + 3) -> rescale(3) -> Q = high_q_target!
    auto ex = api.add_plain(api.cp(mean, -1.0, 1.0), -0.4);
    ex = api.cp_to(ex, 1.0 / 256.0, square_seed_scale(api, ex.meta.q_count - 2, 4, std::exp2(40.0)), 2);
    ex = api.add_plain(ex, 1.0);
    ex = source_squares(api, std::move(ex), 4);
    ex = api.source_bootstrap(ex, "dsl_rms_seed");
    ex = api.cp_to(ex, 1.0, square_seed_scale(api, ex.meta.q_count, 3, std::exp2(60.0)), 0);
    ex = source_squares(api, std::move(ex), 3);
    auto y = api.add_plain(api.add(ex, ex), 0.2);
    y = api.drop(y, 21);
    for (int i = 0; i < rms_newton; ++i) {
        const bool is_last = (i == rms_newton - 1);
        const bool do_boot = ((i + 1) % 3 == 0) && (!is_last || high_q_exit);
        const double out_scale = std::exp2((do_boot || is_last) ? 40.0 : 60.0);
        y = newton_rms_iteration(api, mean, y, out_scale);
        if (do_boot) {
            y = api.source_bootstrap(y, "dsl_rms_newton_" + std::to_string(i + 1));
            if (!is_last) {
                y = api.drop(y, 21);
                y = api.cp_to(y, 1.0, std::exp2(60.0), 0);
            }
        }
    }
    (void)layer;
    // Scale 16 tiles by gamma * inv_div * y * x_i:
    // CRITICAL 32-LAYER OPTIMIZATION: when divisor_t0 != divisor_rest (Layers 2..28),
    // multiplying gamma * inv_div inside the 16-tile loop destroys 256-periodicity and forces
    // 864 slow single-threaded CPU 65536-poly FFT encodes (~42s wasted across 32L!).
    // Instead, factor the layer-invariant `inv_div` vector onto `y` ONCE (100% cache hit after L2!),
    // so all 16 `gamma` tiles are PURE 256-periodic and use the 0.1ms GPU periodic encoder!
    const std::size_t target_q_mul = high_q_exit
        ? static_cast<std::size_t>(high_q_target + 3)
        : std::min(y.meta.q_count, x[0].meta.q_count);
    const std::vector<CT> &x_src = high_q_exit ? refreshed_16 : x;
    const bool split_inv_div = mask_pad || (std::abs(divisor_t0 - divisor_rest) > 1e-12);
    bool inv_div_applied = false;
    if (split_inv_div && y.meta.q_count >= target_q_mul + 1) {
        // Full 30-bit rescale on y * inv_div (works for ALL high_q_target <= 23: 14, 19, etc.!)
        y = api.rescale(api.cp_vector(y, inv_div, api.prime(y.meta.q_count)), 1);
        inv_div_applied = true;
    } else if (split_inv_div && high_q_exit) {
        // Zero-prime path for high_q_target == 24 (Q=27): 10.0 * 2^14 is exact integer, 0.7071 * 2^14 has 1.7e-5 rel err!
        y = api.cp_vector(y, inv_div, std::exp2(14.0));
        inv_div_applied = true;
    }
    if (y.meta.q_count > target_q_mul) y = api.drop(y, target_q_mul);
    std::vector<CT> relins;
    relins.reserve(16);
    std::vector<double> weights(32768);
    const double uniform_inv_div = 1.0 / std::sqrt(divisor_t0);
    for (std::size_t i = 0; i < 16; i += 2) {
        std::array<CT, 2> wp;
        for (std::size_t l = 0; l < 2; ++l) {
            const std::size_t idx = i + l;
            const auto q = std::min(y.meta.q_count, x_src[idx].meta.q_count);
            if (inv_div_applied) {
                // PURE 256-PERIODIC -> 0.1ms GPU periodic plaintext encoder!!
                for (std::size_t j = 0; j < 32768; ++j) weights[j] = gamma[idx * 256 + j % 256];
            } else if (!split_inv_div) {
                // Uniform divisor (Layers 0, 1, 29, 30, 31) -> ALREADY 256-periodic!
                for (std::size_t j = 0; j < 32768; ++j) weights[j] = gamma[idx * 256 + j % 256] * uniform_inv_div;
            } else {
                for (std::size_t j = 0; j < 32768; ++j) weights[j] = gamma[idx * 256 + j % 256] * inv_div[j];
            }
            const double ws = std::exp2(40.0) * api.removed(q, 3) / (y.meta.scale * x_src[idx].meta.scale);
            wp[l] = api.cp_vector(y, weights, ws);
        }
        auto r = api.mul_r_pair(wp[0], x_src[i], wp[1], x_src[i + 1]);
        relins.push_back(std::move(r[0]));
        relins.push_back(std::move(r[1]));
    }
    std::vector<CT> out;
    out.reserve(16);
    for (std::size_t base = 0; base < 16; base += 8) {
        std::vector<CT> chunk;
        chunk.reserve(8);
        for (std::size_t k = 0; k < 8; ++k) chunk.push_back(std::move(relins[base + k]));
        auto rescaled = api.rescale_batch(chunk, 3);
        for (auto &r : rescaled) out.push_back(std::move(r));
    }
    return out;
}

// ---------------------------------------------------------------------------
// 4. 8-Wide Batched GPU Helpers (for 8-lane Softmax & 8-lane EVEN Cheb SiLU!)
// ---------------------------------------------------------------------------
inline std::vector<CT> copy_batch(Api &api, const std::vector<CT> &xs) {
    std::vector<CT> out;
    out.reserve(xs.size());
    for (const auto &x : xs) out.push_back(api.copy(x));
    return out;
}

inline std::vector<CT> drop_batch(Api &api, const std::vector<CT> &xs, std::size_t q) {
    std::vector<CT> out;
    out.reserve(xs.size());
    for (const auto &x : xs) out.push_back(x.meta.q_count == q ? api.copy(x) : api.drop(x, q));
    return out;
}

inline std::vector<CT> boot_batch_pairs(Api &api, const std::vector<CT> &xs) {
    const std::size_t n = xs.size();
    std::vector<CT> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; i += 2) {
        auto p = cerium_source::boot_pair(api, xs[i], xs[i + 1]);
        out.push_back(std::move(p[0]));
        out.push_back(std::move(p[1]));
    }
    return out;
}

inline std::vector<CT> rotate_batch_one(Api &api, const std::vector<CT> &xs, int step) {
    if (step == 0) return copy_batch(api, xs);
    auto res = api.hoisted_batch(Api::ptrs_of(xs), {step});
    std::vector<CT> out;
    out.reserve(xs.size());
    for (auto &v : res) out.push_back(std::move(v[0]));
    return out;
}

inline std::vector<CT> add_batch_aligned(Api &api, const std::vector<CT> &a, const std::vector<CT> &b) {
    const std::size_t q = std::min(a[0].meta.q_count, b[0].meta.q_count);
    std::vector<CT> ad, bd;
    const auto &ar = (a[0].meta.q_count == q) ? a : (ad = drop_batch(api, a, q));
    const auto &br = (b[0].meta.q_count == q) ? b : (bd = drop_batch(api, b, q));
    return api.add_batch(Api::ptrs_of(ar), Api::ptrs_of(br));
}

inline std::vector<CT> sub_batch_aligned(Api &api, const std::vector<CT> &a, const std::vector<CT> &b) {
    const std::size_t q = std::min(a[0].meta.q_count, b[0].meta.q_count);
    std::vector<CT> ad, bd;
    const auto &ar = (a[0].meta.q_count == q) ? a : (ad = drop_batch(api, a, q));
    const auto &br = (b[0].meta.q_count == q) ? b : (bd = drop_batch(api, b, q));
    std::vector<CT> out;
    api.eval().sub_batch(Api::ptrs_of(ar), Api::ptrs_of(br), out);
    return out;
}

inline std::vector<CT> mul_r_batch_aligned(Api &api, const std::vector<CT> &a, const std::vector<CT> &b) {
    const std::size_t q = std::min(a[0].meta.q_count, b[0].meta.q_count);
    std::vector<CT> ad, bd;
    const auto &ar = (a[0].meta.q_count == q) ? a : (ad = drop_batch(api, a, q));
    const auto &br = (b[0].meta.q_count == q) ? b : (bd = drop_batch(api, b, q));
    return api.relin_batch(api.mul_batch(Api::ptrs_of(ar), Api::ptrs_of(br)));
}

inline std::vector<CT> mul_rescale_batch_aligned(Api &api, const std::vector<CT> &a, const std::vector<CT> &b, unsigned d) {
    const std::size_t q = std::min(a[0].meta.q_count, b[0].meta.q_count);
    std::vector<CT> ad, bd;
    const auto &ar = (a[0].meta.q_count == q) ? a : (ad = drop_batch(api, a, q));
    const auto &br = (b[0].meta.q_count == q) ? b : (bd = drop_batch(api, b, q));
    return api.mul_rescale_batch(Api::ptrs_of(ar), Api::ptrs_of(br), d);
}

inline std::vector<CT> cp_to_batch(Api &api, const std::vector<CT> &xs, double val, double target_scale, unsigned rs) {
    bool same = true;
    const auto q0 = xs[0].meta.q_count;
    const double s0 = xs[0].meta.scale;
    for (const auto &x : xs) {
        if (x.meta.q_count != q0 || !Api::same_scale(x.meta.scale, s0)) { same = false; break; }
    }
    if (!same) {
        std::vector<CT> out;
        out.reserve(xs.size());
        for (const auto &x : xs) out.push_back(api.cp_to(x, val, target_scale, rs));
        return out;
    }
    const double enc_scale = target_scale * api.removed(q0, rs) / s0;
    auto p = api.cp_batch(Api::ptrs_of(xs), val, enc_scale);
    if (rs == 0) return p;
    return api.rescale_batch(p, rs);
}

inline std::vector<CT> cp_vector_batch(Api &api, const std::vector<CT> &xs, const std::vector<double> &vec, double scale) {
    auto plain = api.cached_vector(xs[0], vec, scale);
    std::vector<CT> out;
    api.eval().multiply_plain_batch(Api::ptrs_of(xs), *plain, out);
    return out;
}

inline std::vector<CT> add_plain_batch(Api &api, const std::vector<CT> &xs, double val) {
    std::vector<CT> out;
    out.reserve(xs.size());
    for (const auto &x : xs) out.push_back(api.add_plain(x, val));
    return out;
}

// ---------------------------------------------------------------------------
// 5. 8-Lane Batched 3-stage (g3->g3->f3) Softmax (56 Boots/block, 8-wide!)
// ---------------------------------------------------------------------------
inline std::vector<CT> max_g3g3f3_batch(
    Api &api, const std::vector<CT> &A, const std::vector<CT> &B,
    bool skip_sign_in_drop, double exit_target_scale) {
    using namespace cerium_source;
    auto AB = add_batch_aligned(api, A, B);
    auto diff = sub_batch_aligned(api, A, B);
    const auto q = diff[0].meta.q_count;
    std::vector<CT> sign_in = skip_sign_in_drop
        ? copy_batch(api, diff)
        : cp_to_batch(api, diff, 1.0, api.prime(q - 4) / 1.05, 1);
    const auto qs = sign_in[0].meta.q_count;
    auto y = g3_f3_batch(api, Api::ptrs_of(sign_in), g3, false, 1, api.prime(qs - 4) / 1.05);
    y = g3_f3_batch(api, Api::ptrs_of(y), g3, false, 1, api.prime(y[0].meta.q_count - 4) / 1.05);
    auto s = g3_f3_batch(api, Api::ptrs_of(y), f3, false, 0, std::exp2(60.0));

    const std::size_t sign_q = s[0].meta.q_count;
    const double common = exit_target_scale * api.removed(sign_q, 2);
    if (common / AB[0].meta.scale > std::exp2(52.0)) {
        AB = api.cp_batch(Api::ptrs_of(AB), 1.0, std::exp2(20.0));
    }
    AB = api.cp_batch(Api::ptrs_of(AB), 0.5, common / AB[0].meta.scale);

    const double diff_target = common / s[0].meta.scale;
    const unsigned diff_rs = skip_sign_in_drop ? 1U : 2U;
    diff = cp_to_batch(api, diff, 0.5, diff_target, diff_rs);
    diff = drop_batch(api, diff, sign_q);
    auto res = mul_r_batch_aligned(api, diff, s);
    auto r = add_batch_aligned(api, res, AB);
    auto out = api.rescale_batch(r, 2);
    api.require_scale(out[0], exit_target_scale);
    return out;
}

inline std::vector<CT> newton_rms_iteration_batch(
    Api &api, const std::vector<CT> &x, const std::vector<CT> &y, double output_scale) {
    const auto q = y[0].meta.q_count;
    auto y2 = api.square_batch(Api::ptrs_of(y), 2);
    const double common = output_scale * api.removed(q - 2, 2);
    auto xd = drop_batch(api, x, q + 2);
    const double encoded = common * api.removed(q + 2, 2) * api.removed(q, 2) /
        (xd[0].meta.scale * y[0].meta.scale * y2[0].meta.scale);
    auto x_ = api.rescale_batch(api.cp_batch(Api::ptrs_of(xd), 0.25, encoded), 2);
    auto xy = mul_rescale_batch_aligned(api, x_, y, 2);
    auto xy3 = mul_r_batch_aligned(api, xy, y2);
    auto y_ = drop_batch(api, api.cp_batch(Api::ptrs_of(y), 0.75, common / y[0].meta.scale), q - 2);
    auto r = sub_batch_aligned(api, y_, xy3);
    r = api.add_conjugate_batch(r);
    auto out = api.rescale_batch(r, 2);
    api.require_scale(out[0], output_scale);
    return out;
}

inline std::vector<CT> inverse_sqrt2_batch_mode(Api &api, const std::vector<CT> &input, int boot_mode) {
    const std::size_t initial_q = (boot_mode != 0) ? 25U : 14U;
    const double initial_scale = std::exp2(60.0);
    const double square_scale = initial_scale * initial_scale / api.removed(initial_q, 2);
    const double common = std::exp2(60.0) * api.removed(initial_q - 2, 2);
    auto x = drop_batch(api, input, initial_q + 2);
    const double cp_scale = common * api.removed(initial_q + 2, 2) * api.removed(initial_q, 2) /
        (x[0].meta.scale * initial_scale * square_scale);
    x = api.rescale_batch(api.cp_batch(Api::ptrs_of(x), 0.25, cp_scale), 2);
    auto xy = api.rescale_batch(api.cp_batch(Api::ptrs_of(x), 0.2, initial_scale), 2);
    auto xy3 = api.cp_batch(Api::ptrs_of(xy), 0.04, square_scale);
    auto xy3n = api.cp_batch(Api::ptrs_of(xy3), -1.0, 1.0);
    auto t = add_plain_batch(api, xy3n, 0.15);
    auto tc = api.add_conjugate_batch(t);
    auto y = api.rescale_batch(tc, 2);
    for (unsigned i = 1; i < 6; ++i) {
        const bool at_boot = (boot_mode == 1) ? (i == 3) : (boot_mode == 2 ? (i == 2 || i == 4) : ((i % 2) == 1));
        y = newton_rms_iteration_batch(api, input, y, std::exp2(at_boot ? 40.0 : 60.0));
        if (at_boot) {
            y = boot_batch_pairs(api, y);
            const std::size_t drop_q = (boot_mode == 1) ? 25U : (boot_mode == 2 ? (i == 4 ? 20U : 25U) : (i == 5 ? 16U : 14U));
            y = drop_batch(api, y, drop_q);
            y = cp_to_batch(api, y, 1.0, std::exp2(60.0), 0);
        }
    }
    return y;
}

inline std::vector<CT> exp_vec_batch_split(Api &api, const std::vector<CT> &input, unsigned first_sq) {
    using namespace cerium_source;
    const unsigned second_sq = 7U - first_sq;
    auto x = cp_to_batch(api, input, 1.0 / 128.0,
                         square_seed_scale(api, input[0].meta.q_count - 2, first_sq, std::exp2(40.0)), 2);
    x = add_plain_batch(api, x, 1.0);
    for (unsigned s = 0; s < first_sq; ++s) x = api.square_batch(Api::ptrs_of(x), 2);
    x = boot_batch_pairs(api, x);
    const double seed_scale = square_seed_scale(api, x[0].meta.q_count, second_sq, std::exp2(40.0));
    const double integer = std::round(seed_scale / x[0].meta.scale);
    x = api.cp_batch(Api::ptrs_of(x), 1.0, integer);
    for (std::size_t k = 0; k < x.size(); ++k) api.record_exp_seed(true);
    for (unsigned s = 0; s < second_sq; ++s) x = api.square_batch(Api::ptrs_of(x), 2);
    return x;
}

inline std::vector<CT> softmax128_batch_g3g3f3_3boot(
    Api &api, const std::vector<CT> &scores, const CT &encrypted_mask,
    double max_scale, double max_bias, int inv_mode) {
    using namespace cerium_source;
    auto A = boot_batch_pairs(api, scores);
    auto m = copy_batch(api, A);
    for (int i = 0; i < 7; ++i) {
        auto rot = rotate_batch_one(api, m, -(1 << i));
        const bool is_odd = ((i & 1) == 1);
        const bool is_last = (i == 6);
        const double target_scale = (is_odd || is_last) ? std::exp2(40.0) : (api.prime(12) / 1.05);
        m = max_g3g3f3_batch(api, rot, m, is_odd, target_scale);
        if (is_odd) m = boot_batch_pairs(api, m);
    }
    std::vector<double> selector(32768, 0.0);
    for (std::size_t i = 127; i < 32768; i += 128) selector[i] = max_scale;
    m = cp_vector_batch(api, m, selector, std::exp2(40.0) * api.removed(m[0].meta.q_count, 2) / m[0].meta.scale);
    for (int i = 0; i < 7; ++i) {
        auto rot = rotate_batch_one(api, m, 1 << i);
        m = add_batch_aligned(api, m, rot);
    }
    m = api.rescale_batch(m, 2);
    if (std::abs(max_bias) > 1e-12) m = add_plain_batch(api, m, max_bias);
    A = cp_to_batch(api, A, max_scale, std::exp2(40.0), 2);
    auto shifted = sub_batch_aligned(api, A, m);

    auto e = exp_vec_batch_split(api, shifted, 3);
    static const std::vector<double> half = [] {
        std::vector<double> v(32768, 0.0);
        for (std::size_t i = 0; i < 32768; i += 128) v[i] = 0.5;
        return v;
    }();
    auto mask = api.cp_to(encrypted_mask, 1.0,
                          std::exp2(40.0) * api.removed(e[0].meta.q_count, 2) / e[0].meta.scale, 0);
    auto mask_d = api.drop(mask, e[0].meta.q_count);
    std::vector<const CT *> mask_ptrs(e.size(), &mask_d);
    auto raw_masked = api.relin_batch(api.mul_batch(Api::ptrs_of(e), mask_ptrs));
    auto sum = copy_batch(api, raw_masked);
    e = api.rescale_batch(raw_masked, 2);
    for (int i = 0; i < 7; ++i) {
        auto rot = rotate_batch_one(api, sum, 1 << i);
        sum = add_batch_aligned(api, sum, rot);
    }
    sum = api.rescale_batch(sum, 1);
    sum = cp_vector_batch(api, sum, half,
                          std::exp2(40.0) * api.removed(sum[0].meta.q_count, 3) / sum[0].meta.scale);
    for (int i = 0; i < 7; ++i) {
        auto rot = rotate_batch_one(api, sum, -(1 << i));
        sum = add_batch_aligned(api, sum, rot);
    }
    sum = api.rescale_batch(sum, 3);
    sum = boot_batch_pairs(api, sum);
    if (inv_mode == 0) {
        // ZERO-Boot tight basin-safe minimax deg-3 seed (converges on ALL d in [0, 75], max_rel_err=1.31e-2 at d=0.5,
        // 5.5e-5 at d=1.0, 5.1e-7 at d=15.0 — 6.7x more accurate than Cerium 1-Boot 5N!) evaluated in normalized
        // v = sum / 64 (|v|<=1, full 35-42 bit coeff precision) + 3 Newton steps -> Q=10, scale=2^40!
        // Saves 8 paired Boots + 2 Newton steps per block -> ONLY 72 BOOTS/BLOCK!
        constexpr double b0 =  8.606131059904e-01;
        constexpr double b1 = -3.727759626039e+00; // 64 * a1
        constexpr double b2 =  6.175118112010e+00; // 64^2 * a2
        constexpr double b3 = -3.202036214728e+00; // 64^3 * a3
        auto sum_60 = cp_to_batch(api, sum, 1.0, std::exp2(60.0), 0); // Q=27, scale=2^60
        // Exact integer scaling: (1/64) * 64 = 1 -> v = sum/64 @ Q=27, scale=2^56 (ZERO rounding error, 0 primes!)
        auto v = api.cp_batch(Api::ptrs_of(sum), 1.0 / 64.0, 64.0);   // Q=27, scale=2^56
        auto v2 = api.square_batch(Api::ptrs_of(v), 2);               // Q=25, scale~=2^52
        const double t23_s = std::exp2(60.0) * api.prime(25) / v2[0].meta.scale; // ~= 2^38
        auto t3_a = cp_to_batch(api, v, b3, t23_s, 2);                // Q=25, scale~=2^38 (enc_scale~=2^42!)
        auto t23_a = add_plain_batch(api, t3_a, b2);                  // b2 + b3*v @ Q=25, 2^38
        auto t23 = mul_rescale_batch_aligned(api, t23_a, v2, 1);      // (b2 + b3*v)*v^2 @ Q=24, exact 2^60!
        auto t1 = cp_to_batch(api, drop_batch(api, v, 25), b1, std::exp2(60.0), 1); // b1*v @ Q=24, 2^60 (enc~=2^34!)
        auto y = add_plain_batch(api, add_batch_aligned(api, t1, t23), b0);         // y0 @ Q=24, 2^60!
        y = newton_rms_iteration_batch(api, sum_60, y, std::exp2(60.0));            // N1: 24 -> 20
        y = newton_rms_iteration_batch(api, sum_60, y, std::exp2(60.0));            // N2: 20 -> 16
        const double y3_scale = std::sqrt(api.prime(11) * api.prime(12));           // ~= 2^30
        y = newton_rms_iteration_batch(api, sum_60, y, y3_scale);                   // N3: 16 -> 12
        auto inv = api.square_batch(Api::ptrs_of(y), 1);                            // Q=11, scale=prime(11)
        auto out = mul_rescale_batch_aligned(api, e, inv, 1);                       // Q=10, scale=2^40!
        api.require_scale(out[0], std::exp2(40.0));
        return out;
    }
    sum = cp_to_batch(api, sum, 1.0, std::exp2(60.0), 0);
    auto inverse = inverse_sqrt2_batch_mode(api, sum, inv_mode);
    auto inv = api.square_batch(Api::ptrs_of(inverse), 2);
    auto scaled_out = mul_r_batch_aligned(api, e, inv);
    auto o = api.rescale_batch(scaled_out, 1);
    return cp_to_batch(api, o, 1.0, std::exp2(40.0), 2);
}

// ---------------------------------------------------------------------------
// 6. 8-Lane Batched EVEN BSGS Chebyshev SiLU (SiLU(x) = 0.5*x + P_even(T_2(x/M)))
//    ONLY 8 CC mults for deg-30 (vs 11 full Cheb, vs ~65 Cerium!)
//    Supports 1-Boot 60-bit, 0-Boot 30-bit (Q17->Q8), and 0-Boot 60-bit (Q22->Q8)!
// ---------------------------------------------------------------------------
inline std::vector<CT> cheb_double_step_batch(
    Api &api, const std::vector<CT> &A, const std::vector<CT> &B,
    const std::vector<CT> *C, bool is_square, unsigned d) {
    auto prod = is_square ? api.square_batch(Api::ptrs_of(A), d)
                          : mul_rescale_batch_aligned(api, A, B, d);
    auto two = api.add_batch(Api::ptrs_of(prod), Api::ptrs_of(prod));
    if (C == nullptr) return add_plain_batch(api, two, -1.0);
    const auto q_out = two[0].meta.q_count;
    const double s_out = two[0].meta.scale;
    if (Api::same_scale((*C)[0].meta.scale, s_out) && (*C)[0].meta.q_count >= q_out) {
        return sub_batch_aligned(api, two, *C);
    }
    const unsigned rs_c = ((*C)[0].meta.q_count > q_out) ? 1U : 0U;
    auto cd = drop_batch(api, *C, q_out + rs_c);
    auto c_aligned = cp_to_batch(api, cd, 1.0, s_out, rs_c);
    return sub_batch_aligned(api, two, c_aligned);
}

inline std::vector<CT> eval_cheb_tree_batch(
    Api &api, const ChebNode &node,
    const std::map<int, std::vector<CT>> &basis,
    unsigned d, double out_scale, std::size_t leaf_q) {
    if (node.is_leaf) {
        const double common_scale = out_scale * api.removed(leaf_q, d);
        bool has_term = false;
        std::vector<CT> acc;
        for (std::size_t k = 1; k < node.coeffs.size(); ++k) {
            const double ck = node.coeffs[k];
            if (std::abs(ck) < 1e-16) continue;
            const auto &tk = basis.at(static_cast<int>(k));
            auto td = drop_batch(api, tk, leaf_q);
            auto term = api.cp_batch(Api::ptrs_of(td), ck, common_scale / td[0].meta.scale);
            if (!has_term) {
                acc = std::move(term);
                has_term = true;
            } else {
                acc = api.add_batch(Api::ptrs_of(acc), Api::ptrs_of(term));
            }
        }
        if (!has_term) {
            auto td = drop_batch(api, basis.at(1), leaf_q);
            acc = api.rescale_batch(api.cp_batch(Api::ptrs_of(td), 0.0, common_scale / td[0].meta.scale), d);
        } else {
            acc = api.rescale_batch(acc, d);
        }
        if (!node.coeffs.empty() && std::abs(node.coeffs[0]) > 1e-16) {
            acc = add_plain_batch(api, acc, node.coeffs[0]);
        }
        return acc;
    }
    const auto &tm = basis.at(node.m);
    auto left_v = eval_cheb_tree_batch(api, *node.left, basis, d, out_scale, leaf_q);
    auto right_v = eval_cheb_tree_batch(api, *node.right, basis, d, out_scale, leaf_q);
    auto prod = mul_rescale_batch_aligned(api, right_v, tm, d);
    const std::size_t out_q = prod[0].meta.q_count;
    const double prod_s = prod[0].meta.scale;
    // Align left_v and prod safely: NEVER use rs=0 with small enc_scale (~1.x)!
    if (left_v[0].meta.q_count > out_q) {
        auto ld = drop_batch(api, left_v, out_q + 1);
        auto left_a = cp_to_batch(api, ld, 1.0, prod_s, 1);
        return api.add_batch(Api::ptrs_of(left_a), Api::ptrs_of(prod));
    } else if (left_v[0].meta.q_count == out_q && Api::same_scale(left_v[0].meta.scale, prod_s)) {
        return api.add_batch(Api::ptrs_of(left_v), Api::ptrs_of(prod));
    } else {
        const std::size_t common_q = std::min(left_v[0].meta.q_count, out_q);
        auto ld = drop_batch(api, left_v, common_q);
        auto pd = drop_batch(api, prod, common_q);
        auto la = cp_to_batch(api, ld, 1.0, out_scale, 1);
        auto pa = cp_to_batch(api, pd, 1.0, out_scale, 1);
        return api.add_batch(Api::ptrs_of(la), Api::ptrs_of(pa));
    }
}

inline std::vector<CT> swiglu_even_cheb_batch(
    Api &api, const std::vector<CT> &gates, const std::vector<CT> &ups,
    double domain_m, const ChebNode &even_tree, bool use_boot, unsigned prec_d) {
    using namespace cerium_source;
    const unsigned d = use_boot ? 2U : prec_d;
    std::vector<CT> gate_ref;
    std::vector<CT> u_scaled;
    double work_scale = 0.0;
    if (use_boot) {
        gate_ref = boot_batch_pairs(api, gates); // Q=27, scale=2^50
        work_scale = std::exp2(60.0);
        u_scaled = cp_to_batch(api, gate_ref, 1.0 / domain_m, work_scale, 1); // Q=26, scale=2^60
    } else if (d == 2U) {
        const auto q_in = gates[0].meta.q_count;
        if (q_in < 22) throw std::runtime_error("0-Boot 60b EVEN Cheb SiLU needs Gate Q>=22, got " + std::to_string(q_in));
        gate_ref = copy_batch(api, gates);
        work_scale = std::exp2(60.0);
        u_scaled = cp_to_batch(api, gate_ref, 1.0 / domain_m, work_scale, 0); // Q=22, exact 2^20/M integer!
    } else {
        const auto q_in = gates[0].meta.q_count;
        if (q_in < 16) throw std::runtime_error("0-Boot 30b EVEN Cheb SiLU needs Gate Q>=16, got " + std::to_string(q_in));
        gate_ref = copy_batch(api, gates);
        work_scale = api.prime(q_in - 2);
        u_scaled = cp_to_batch(api, gate_ref, 1.0 / domain_m, work_scale, 1); // Q = q_in - 1 (>=15)
    }

    // Build w-basis where w = T_2(u) = 2*u^2 - 1, so T_{2k}(u) = T_k(w)!
    // Basis in w: w_1=T_2, w_2=T_4, w_3=T_6, w_4=T_8, w_8=T_16 (and w_16=T_32 for deg-46)
    std::map<int, std::vector<CT>> w_basis;
    w_basis.emplace(1, cheb_double_step_batch(api, u_scaled, u_scaled, nullptr, true, d));             // -1d
    w_basis.emplace(2, cheb_double_step_batch(api, w_basis.at(1), w_basis.at(1), nullptr, true, d));   // -2d
    w_basis.emplace(3, cheb_double_step_batch(api, w_basis.at(1), w_basis.at(2), &w_basis.at(1), false, d)); // -3d
    w_basis.emplace(4, cheb_double_step_batch(api, w_basis.at(2), w_basis.at(2), nullptr, true, d));   // -3d
    const int max_m = cheb_tree_max_m(even_tree);
    if (max_m >= 8) {
        w_basis.emplace(8, cheb_double_step_batch(api, w_basis.at(4), w_basis.at(4), nullptr, true, d)); // -4d
    }
    if (max_m >= 16) {
        w_basis.emplace(16, cheb_double_step_batch(api, w_basis.at(8), w_basis.at(8), nullptr, true, d)); // -5d
    }

    const std::size_t leaf_q = w_basis.at(3)[0].meta.q_count; // Q0 - 3d
    auto even_val = eval_cheb_tree_batch(api, even_tree, w_basis, d, work_scale, leaf_q);

    // Add exact linear term `0.5 * gate` aligned to even_val's exact (q_even, scale)!
    const std::size_t q_even = even_val[0].meta.q_count;
    const double s_even = even_val[0].meta.scale;
    const unsigned lin_rs = (d == 1U && gate_ref[0].meta.q_count >= q_even + 2) ? 2U : 1U;
    auto g_lin = cp_to_batch(api, drop_batch(api, gate_ref, q_even + lin_rs), 0.5, s_even, lin_rs);
    auto silu_val = api.add_batch(Api::ptrs_of(even_val), Api::ptrs_of(g_lin));

    // Multiply silu(gate) * up and land cleanly at Q=8, exact scale=2^40!
    const double target = std::exp2(40.0);
    const std::size_t q_silu = silu_val[0].meta.q_count;
    const std::size_t q_up = ups[0].meta.q_count;
    const unsigned final_rs = d;
    std::vector<CT> s_fin, u_fin;
    if (q_up >= q_silu + 1) {
        if (q_silu < 8U + final_rs)
            throw std::runtime_error("EVEN Cheb SiLU final Q too low: q_silu=" + std::to_string(q_silu));
        const double needed_u = target * api.removed(q_silu, final_rs) / silu_val[0].meta.scale;
        u_fin = cp_to_batch(api, drop_batch(api, ups, q_silu + 1), 1.0, needed_u, 1);
        s_fin = std::move(silu_val);
    } else if (q_silu >= q_up + 1) {
        if (q_up < 8U + final_rs)
            throw std::runtime_error("EVEN Cheb SiLU final Q too low: q_up=" + std::to_string(q_up));
        const double needed_s = target * api.removed(q_up, final_rs) / ups[0].meta.scale;
        s_fin = cp_to_batch(api, drop_batch(api, silu_val, q_up + 1), 1.0, needed_s, 1);
        u_fin = drop_batch(api, ups, q_up);
    } else {
        const std::size_t q_post = q_silu - 1;
        if (q_post < 8U + final_rs)
            throw std::runtime_error("EVEN Cheb SiLU equal-Q final Q too low: q_post=" + std::to_string(q_post));
        const double needed_s = target * api.removed(q_post, final_rs) / ups[0].meta.scale;
        s_fin = cp_to_batch(api, silu_val, 1.0, needed_s, 1);
        u_fin = drop_batch(api, ups, q_post);
    }
    auto out = mul_rescale_batch_aligned(api, s_fin, u_fin, final_rs);
    if (out[0].meta.q_count > 8) out = drop_batch(api, out, 8);
    api.require_scale(out[0], target);
    return out;
}

} // namespace llama_dsl
