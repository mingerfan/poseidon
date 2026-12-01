#pragma once

#include "defines.h"
#include "poseidon/basics/util/polyarithsmallmod.h"
#include "poseidon/basics/util/polycore.h"
#include "poseidon/basics/util/rns.h"
#include <stdexcept>
#include <unordered_map>

using namespace std;
namespace poseidon
{
namespace util
{

class RNSToolQP
{
    friend RNSIter;

public:
    RNSToolQP(std::size_t poly_modulus_degree, const RNSBase &coeff_modulus_q,
              const RNSBase &coeff_modulus_p, const Modulus &plain_modulus, MemoryPoolHandle pool, std::size_t dnum = 0);

    bool fixed_dnum() const noexcept { return fixed_dnum_ != 0; }
    RNSToolQP(const RNSToolQP &copy) = delete;

    RNSToolQP(RNSToolQP &&source) = delete;

    RNSToolQP &operator=(const RNSToolQP &assign) = delete;

    RNSToolQP &operator=(RNSToolQP &&assign) = delete;

    void mod_up(ConstRNSIter input, RNSIter destination, MemoryPoolHandle pool) const;
    void mod_up_copy_q(ConstRNSIter input, size_t base_idx, RNSIter destination,
                       MemoryPoolHandle pool) const;
    void mod_up_base_q(RNSIter input, size_t base_idx,
                       MemoryPoolHandle pool) const;  // for hybrid,modup to other base_q rns
    void mod_up_base_p(ConstRNSIter input, size_t base_idx, RNSIter destination,
                       MemoryPoolHandle pool) const;  // for hybrid,modup to base_p rns
    void mod_up_from_one_base_q(RNSIter input, size_t base_idx,
                                MemoryPoolHandle pool) const;  // for hybrid
    void mod_up_from_one_base_p(ConstRNSIter input, size_t base_idx, RNSIter destination,
                                MemoryPoolHandle pool) const;  // for hybrid

    void mod_down(ConstRNSIter input_q, ConstRNSIter input_p, RNSIter destination,
                  MemoryPoolHandle pool) const;
    // Exact centered P representative, giving round(input/P) in base Q.
    // This avoids the biased rounding of approximate P-to-Q conversion in CKKS.
    // With t > 1, subtract a centered multiple of t congruent to input_p,
    // preserving BGV's plaintext modulus during division by P.
    void mod_down_centered(ConstRNSIter input_q, ConstRNSIter input_p,
                           RNSIter destination, MemoryPoolHandle pool, std::uint64_t t = 1) const;
    POSEIDON_NODISCARD inline auto p_mod_qi() const noexcept { return prod_p_mod_qi_.get(); }

    POSEIDON_NODISCARD inline auto p_inv_mod_qi() const noexcept
    {
        return prod_p_inv_mod_qi_.get();
    }

    POSEIDON_NODISCARD inline auto base_q() const noexcept { return base_q_.get(); }

    POSEIDON_NODISCARD inline auto base_p() const noexcept { return base_p_.get(); }

    POSEIDON_NODISCARD inline auto base_qp() const noexcept { return base_qp_.get(); }

    POSEIDON_NODISCARD inline const BaseConverter &base_p_to_q_conv() const
    {
        if (base_p_to_q_conv_.get() == nullptr)
        {
            throw std::logic_error("base_p_to_q_conv is not initialized");
        }
        return *base_p_to_q_conv_;
    }

    POSEIDON_NODISCARD inline std::size_t decomp_count() const noexcept
    {
        return rnstool_decomp_.size();
    }

    POSEIDON_NODISCARD inline const auto &decomp(std::size_t index) const
    {
        if (index >= rnstool_decomp_.size())
        {
            throw std::out_of_range("decomp index is out of range");
        }
        return rnstool_decomp_[index];
    }

private:
    class RNSToolInter
    {
    public:
        RNSToolInter(const RNSBase &q, const RNSBase &p, size_t begin, size_t end, bool fixed_dnum,
                     MemoryPoolHandle pool = MemoryManager::GetPool())
            : pool_(std::move(pool))
        {
            initialize(q, p, begin, end, fixed_dnum);
        }

        POSEIDON_NODISCARD inline size_t base_start_idx() const { return base_start_idx_; }
        POSEIDON_NODISCARD inline size_t base_last_idx() const { return base_last_idx_; }
        POSEIDON_NODISCARD inline size_t base_end_idx() const { return base_end_idx_; }
        POSEIDON_NODISCARD inline const unordered_map<size_t, const Pointer<BaseConverter>> &
        single_obase_q_conv_map() const
        {
            return single_obase_q_conv_map_;
        }

        POSEIDON_NODISCARD inline const Pointer<BaseConverter> &obase_p_conv() const
        {
            return obase_p_conv_;
        }

        POSEIDON_NODISCARD inline bool has_base_conversion() const noexcept
        {
            return obase_p_conv_.get() != nullptr;
        }

    private:
        void initialize(const RNSBase &q, const RNSBase &p, size_t begin, size_t end, bool fixed_dnum);
        size_t base_start_idx_ = 0;
        size_t base_last_idx_ = 0;
        size_t base_end_idx_ = 0;
        MemoryPoolHandle pool_;
        Pointer<RNSBase> base_qi_;  // for hybrid
        unordered_map<size_t, const Pointer<BaseConverter>> single_obase_q_conv_map_;
        Pointer<BaseConverter> obase_p_conv_;
    };

    std::size_t fixed_dnum_ = 0;
    std::size_t coeff_count_ = 0;

    MemoryPoolHandle pool_;

    Pointer<RNSBase> base_q_;

    vector<RNSToolInter> rnstool_decomp_;

    Pointer<RNSBase> base_p_;

    Pointer<RNSBase> base_qp_;

    // Base converter: q --> p
    Pointer<BaseConverter> base_q_to_p_conv_;
    // Base converter: p --> q
    Pointer<BaseConverter> base_p_to_q_conv_;

    // Base converter: qp --> q
    Pointer<BaseConverter> base_qp_to_q_conv_;

    // prod(p) mod qi
    Pointer<MultiplyUIntModOperand> prod_p_mod_qi_;
    // prod(p)^-1 mod qi
    Pointer<MultiplyUIntModOperand> prod_p_inv_mod_qi_;

    /**
    Generates the pre-computations for the given parameters.
    */
    void initialize(std::size_t poly_modulus_degree, const RNSBase &q, const RNSBase &p,
                    const Modulus &t);
};
}  // namespace util
}  // namespace poseidon
