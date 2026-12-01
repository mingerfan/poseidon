#pragma once

#include "basics/memorymanager.h"
#include "basics/modulus.h"
#include "basics/util/hash.h"
#include "util/defines.h"
#include "util/pke_params_defines.h"
#include <iostream>
#include <vector>

namespace poseidon
{

using parms_id_type = util::HashFunction::hash_block_type;
const parms_id_type parms_id_zero = util::HashFunction::hash_zero_block;

class ParametersLiteral
{
public:
    inline ParametersLiteral(sec_level_type sec_level = poseidon::sec_level_type::tc128)
        : sec_level_(sec_level)
    {
    }

    ParametersLiteral(SchemeType scheme_type, std::uint32_t log_n, std::uint32_t log_slots,
                      std::uint32_t log_scale, std::uint32_t hamming_weight, std::uint32_t q0_level,
                      Modulus plain_modulus, const std::vector<Modulus> &q,
                      const std::vector<Modulus> &p,
                      sec_level_type sec_level = poseidon::sec_level_type::none,
                      MemoryPoolHandle pool = MemoryManager::GetPool());

    void set_poly_modulus_degree(std::size_t poly_modulus_degree);
    inline void set_plain_modulus(std::uint64_t plain_modulus)
    {
        set_plain_modulus(Modulus(plain_modulus));
    }
    void set_plain_modulus(const Modulus &plain_modulus);
    void set_log_modulus(const std::vector<std::uint32_t> &log_q,
                         const std::vector<std::uint32_t> &log_p);
    void set_sec_level(sec_level_type &sec_level) { this->sec_level_ = sec_level; }

    inline void set_modulus(const std::vector<Modulus> &mod_chain_q,
                            const std::vector<Modulus> &mod_chain_p)
    {
        this->q_ = mod_chain_q;
        this->p_ = mod_chain_p;
        compute_params_id();
    }

    // Zero preserves the legacy fixed-P decomposition. Positive values select
    // HYBRID with this many digit slots at every Q level.
    void set_dnum(std::uint32_t dnum) { dnum_ = dnum; dnum_schedule_.clear(); compute_params_id(); }
    POSEIDON_NODISCARD std::uint32_t dnum() const noexcept { return dnum_; }

    // Indexed by active Q count minus one. All levels retain the complete plan
    // in their identity, so keys from a different plan cannot be interchanged.
    void set_dnum_schedule(const std::vector<std::uint32_t> &schedule);
    void set_adaptive_dnum(); // Minimum feasible dnum within the configured P pool.
    POSEIDON_NODISCARD const std::vector<std::uint32_t> &dnum_schedule() const noexcept
    { return dnum_schedule_; }
    POSEIDON_NODISCARD bool adaptive_dnum() const noexcept { return !dnum_schedule_.empty(); }
    POSEIDON_NODISCARD std::uint32_t dnum_at(std::size_t q_count) const
    { return adaptive_dnum() ? dnum_schedule_.at(q_count - 1) : dnum_; }

    void compute_params_id();
    POSEIDON_NODISCARD inline std::uint32_t degree() const { return 1 << log_n_; }

    POSEIDON_NODISCARD inline std::uint32_t slot() const { return 1 << log_slots_; }

    POSEIDON_NODISCARD inline const parms_id_type &parms_id() const { return params_id_; }

    POSEIDON_NODISCARD inline const SchemeType &scheme() const { return type_; }

    POSEIDON_NODISCARD inline std::uint32_t log_n() const { return log_n_; }

    POSEIDON_NODISCARD inline std::uint32_t log_slots() const { return log_slots_; }

    POSEIDON_NODISCARD inline std::uint32_t hamming_weight() const { return hamming_weight_; }

    POSEIDON_NODISCARD inline std::uint32_t q0_level() const { return q0_level_; }

    POSEIDON_NODISCARD inline const Modulus &plain_modulus() const { return plain_modulus_; }

    POSEIDON_NODISCARD inline const std::vector<Modulus> &q() const { return q_; }

    POSEIDON_NODISCARD inline const std::vector<Modulus> &p() const { return p_; }
    POSEIDON_NODISCARD inline const std::vector<Modulus> coeff_modulus() const
    {
        std::vector<Modulus> result(q_.begin(), q_.end());
        result.insert(result.end(), p_.begin(), p_.end());
        return result;
    }

    POSEIDON_NODISCARD inline std::streamoff
    save_size(compr_mode_type compr_mode = Serialization::compr_mode_default) const
    {
        std::size_t coeff_modulus_total_size =
            coeff_modulus().empty()
                ? std::size_t(0)
                : util::safe_cast<std::size_t>(coeff_modulus()[0].save_size(compr_mode_type::none));
        coeff_modulus_total_size = util::mul_safe(coeff_modulus_total_size, coeff_modulus().size());

        std::size_t members_size = Serialization::ComprSizeEstimate(
            util::add_safe(
                sizeof(std::uint8_t), sizeof(int), 5 * sizeof(std::uint32_t),
                dnum_ ? sizeof(std::uint32_t) : std::size_t(0),
                adaptive_dnum() ? (dnum_schedule_.size() + 1) * sizeof(std::uint32_t) : std::size_t(0),
                2 * sizeof(std::uint64_t),
                coeff_modulus_total_size,
                util::safe_cast<std::size_t>(plain_modulus_.save_size(compr_mode_type::none))),
            compr_mode);

        return util::safe_cast<std::streamoff>(
            util::add_safe(sizeof(Serialization::PoseidonHeader), members_size));
    }

    void save_members(std::ostream &stream) const;

    void load_members(std::istream &stream);

    inline std::streamoff save(std::ostream &stream,
                               compr_mode_type compr_mode = Serialization::compr_mode_default) const
    {
        using namespace std::placeholders;
        return Serialization::Save(std::bind(&ParametersLiteral::save_members, this, _1),
                                   save_size(compr_mode_type::none), stream, compr_mode, false);
    }

    inline std::streamoff save(poseidon_byte *out, std::size_t size,
                               compr_mode_type compr_mode = Serialization::compr_mode_default) const
    {
        using namespace std::placeholders;
        return Serialization::Save(std::bind(&ParametersLiteral::save_members, this, _1),
                                   save_size(compr_mode_type::none), out, size, compr_mode, false);
    }
    inline std::streamoff load(std::istream &stream)
    {
        using namespace std::placeholders;
        ParametersLiteral new_parms;
        auto in_size = Serialization::Load(
            std::bind(&ParametersLiteral::load_members, &new_parms, _1), stream, false);
        std::swap(*this, new_parms);
        return in_size;
    }
    inline std::streamoff load(const poseidon_byte *in, std::size_t size)
    {
        using namespace std::placeholders;
        ParametersLiteral new_parms;
        auto in_size = Serialization::Load(
            std::bind(&ParametersLiteral::load_members, &new_parms, _1), in, size, false);
        std::swap(*this, new_parms);
        return in_size;
    }

    POSEIDON_NODISCARD inline std::uint32_t log_scale() const { return log_scale_; }

    POSEIDON_NODISCARD inline double scale() const { return pow(2.0, log_scale_); }

    POSEIDON_NODISCARD inline poseidon::sec_level_type sec_level() const { return sec_level_; }

protected:
    SchemeType type_;
    std::uint32_t log_n_ = 0;
    std::uint32_t log_slots_ = 0;
    std::uint32_t log_scale_ = 0;
    std::uint32_t hamming_weight_ = 0;
    std::uint32_t dnum_ = 0;
    std::vector<std::uint32_t> dnum_schedule_;
    std::uint32_t q0_level_ = 0;  // merge primes as q0
    Modulus plain_modulus_ = 0;
    std::vector<Modulus> q_{};
    std::vector<Modulus> p_{};
    MemoryPoolHandle pool_;
    parms_id_type params_id_ = parms_id_zero;
    poseidon::sec_level_type sec_level_;
};

class ParametersLiteralDefault : public ParametersLiteral
{
private:
    void init(SchemeType scheme_type, std::uint32_t degree, sec_level_type sec_level);

public:
    ParametersLiteralDefault(SchemeType scheme_type, std::uint32_t degree,
                             sec_level_type sec_level = poseidon::sec_level_type::tc128,
                             MemoryPoolHandle pool = MemoryManager::GetPool());
};

}  // namespace poseidon

namespace std
{
template <> struct hash<poseidon::parms_id_type>
{
    std::size_t operator()(const poseidon::parms_id_type &params_id) const
    {
        std::uint64_t result = 17;
        result = 31 * result + params_id[0];
        result = 31 * result + params_id[1];
        result = 31 * result + params_id[2];
        result = 31 * result + params_id[3];
        return static_cast<std::size_t>(result);
    }
};

};  // namespace std
