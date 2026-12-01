#include "poseidon/key/kswitchkeys.h"
#include <stdexcept>

using namespace std;
using namespace poseidon::util;

namespace poseidon
{
KSwitchKeys &KSwitchKeys::operator=(const KSwitchKeys &assign)
{
    // Check for self-assignment
    if (this == &assign)
    {
        return *this;
    }

    // Copy over fields
    parms_id_ = assign.parms_id_;
    active_q_count_ = assign.active_q_count_;
    active_p_count_ = assign.active_p_count_;
    level_keys_ = assign.level_keys_;

    // Then copy over keys
    keys_.clear();
    size_t keys_dim1 = assign.keys_.size();
    keys_.reserve(keys_dim1);
    for (size_t i = 0; i < keys_dim1; i++)
    {
        size_t keys_dim2 = assign.keys_[i].size();
        keys_.emplace_back();
        keys_[i].reserve(keys_dim2);
        for (size_t j = 0; j < keys_dim2; j++)
        {
            keys_[i].emplace_back(PublicKey(pool_));
            keys_[i][j] = assign.keys_[i][j];
        }
    }

    return *this;
}

void KSwitchKeys::save_members(ostream &stream) const
{
    auto old_except_mask = stream.exceptions();
    try
    {
        // Throw exceptions on ios_base::badbit and ios_base::failbit
        stream.exceptions(ios_base::badbit | ios_base::failbit);

        uint64_t keys_dim1 = static_cast<uint64_t>(keys_.size());
        if (active_q_count_) keys_dim1 |= (std::uint64_t{1} << 63);

        // Save the parms_id
        stream.write(reinterpret_cast<const char *>(&parms_id_), sizeof(parms_id_type));

        // Save the size of keys_
        stream.write(reinterpret_cast<const char *>(&keys_dim1), sizeof(uint64_t));

        // Now loop again over keys_dim1
        for (size_t index = 0; index < keys_.size(); index++)
        {
            // Save second dimension of keys_
            uint64_t keys_dim2 = static_cast<uint64_t>(keys_[index].size());
            stream.write(reinterpret_cast<const char *>(&keys_dim2), sizeof(uint64_t));

            // Loop over keys_dim2 and save all (or none)
            for (size_t j = 0; j < keys_dim2; j++)
            {
                // Save the key
                keys_[index][j].save(stream, compr_mode_type::none);
            }
        }
        if (active_q_count_) {
            const std::uint64_t q = active_q_count_, p = active_p_count_, count = level_keys_.size();
            stream.write(reinterpret_cast<const char *>(&q), sizeof(q));
            stream.write(reinterpret_cast<const char *>(&p), sizeof(p));
            stream.write(reinterpret_cast<const char *>(&count), sizeof(count));
            for (const auto &entry : level_keys_) {
                const std::uint64_t level = entry.first;
                stream.write(reinterpret_cast<const char *>(&level), sizeof(level));
                entry.second.save(stream, compr_mode_type::none);
            }
        }
    }
    catch (const ios_base::failure &)
    {
        stream.exceptions(old_except_mask);
        POSEIDON_THROW_RUNTIME_ERROR("I/O error");
    }
    catch (...)
    {
        stream.exceptions(old_except_mask);
        throw;
    }
    stream.exceptions(old_except_mask);
}

void KSwitchKeys::load_members(const PoseidonContext &context, istream &stream,
                               POSEIDON_MAYBE_UNUSED PoseidonVersion version)
{
    // Create new keys
    vector<vector<PublicKey>> new_keys;

    auto old_except_mask = stream.exceptions();
    try
    {
        // Throw exceptions on ios_base::badbit and ios_base::failbit
        stream.exceptions(ios_base::badbit | ios_base::failbit);

        // Read the parms_id
        stream.read(reinterpret_cast<char *>(&parms_id_), sizeof(parms_id_type));
        // Reject a stale plan before loading any compact key ciphertexts.
        // Their local parameter IDs are absent from a different context.
        if (parms_id_ != context.crt_context()->key_parms_id())
            throw std::invalid_argument("keyswitch key parameters or HYBRID plan mismatch");

        // Read in the size of keys_
        uint64_t keys_dim1 = 0;
        stream.read(reinterpret_cast<char *>(&keys_dim1), sizeof(uint64_t));

        const bool has_levels = (keys_dim1 >> 63) != 0;
        keys_dim1 &= ~(std::uint64_t{1} << 63);
        // Reserve first for dimension of keys_
        new_keys.reserve(safe_cast<size_t>(keys_dim1));

        // Loop over the first dimension of keys_
        for (size_t index = 0; index < keys_dim1; index++)
        {
            // Read the size of the second dimension
            uint64_t keys_dim2 = 0;
            stream.read(reinterpret_cast<char *>(&keys_dim2), sizeof(uint64_t));

            // Don't resize; only reserve
            new_keys.emplace_back();
            new_keys.back().reserve(safe_cast<size_t>(keys_dim2));
            for (size_t j = 0; j < keys_dim2; j++)
            {
                PublicKey key(pool_);
                key.unsafe_load(context, stream);
                new_keys[index].emplace_back(move(key));
            }
        }
        active_q_count_ = active_p_count_ = 0;
        level_keys_.clear();
        if (has_levels) {
            std::uint64_t q, p, count;
            stream.read(reinterpret_cast<char *>(&q), sizeof(q));
            stream.read(reinterpret_cast<char *>(&p), sizeof(p));
            stream.read(reinterpret_cast<char *>(&count), sizeof(count));
            const auto max_q = context.parameters_literal()->q().size();
            if (!context.parameters_literal()->dnum() || !q || q > max_q ||
                !p || p > context.parameters_literal()->p().size() || count >= max_q)
                throw std::invalid_argument("invalid fixed-dnum key metadata");
            active_q_count_ = q; active_p_count_ = p;
            for (std::uint64_t i = 0; i < count; ++i) {
                std::uint64_t level;
                stream.read(reinterpret_cast<char *>(&level), sizeof(level));
                if (!level || level >= q || level_keys_.count(level))
                    throw std::invalid_argument("invalid fixed-dnum key level");
                level_keys_[level].unsafe_load(context, stream);
                if (level_keys_[level].active_q_count() != level ||
                    !level_keys_[level].level_keys().empty())
                    throw std::invalid_argument("invalid nested fixed-dnum key level");
            }
        }
    }
    catch (const ios_base::failure &)
    {
        stream.exceptions(old_except_mask);
        POSEIDON_THROW_RUNTIME_ERROR("I/O error");
    }
    catch (...)
    {
        stream.exceptions(old_except_mask);
        throw;
    }
    stream.exceptions(old_except_mask);

    swap(keys_, new_keys);
}
}  // namespace poseidon
