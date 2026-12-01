#include "keyswitch_hybrid.h"
#include "cpu_hybrid.h"
#include "poseidon/util/debug.h"

using namespace poseidon::util;

namespace poseidon
{
void KSwitchGenHybrid::generate_one_kswitch_key(const SecretKey &prev_secret_key,
                                                ConstRNSIter new_key,
                                                vector<PublicKey> &destination) const
{
    auto global_context_data = context_.crt_context();
    size_t coeff_count = global_context_data->key_context_data()->parms().degree();
    auto &key_context_data = *global_context_data->key_context_data();
    auto &key_modulus = key_context_data.coeff_modulus();
    auto key_rns_qp = key_context_data.qp_rns_tool();
    auto base_q = key_rns_qp->base_q();
    auto base_q_size = key_rns_qp->base_q()->size();
    auto base_p_size = key_rns_qp->base_p()->size();
    auto p_mod_qi = key_context_data.qp_rns_tool()->p_mod_qi();
    auto decomp_count = key_rns_qp->decomp_count();

    // KSwitchKeys data allocated from pool given by MemoryManager::GetPool.
    destination.resize(decomp_count);
    POSEIDON_ALLOCATE_GET_COEFF_ITER(temp, coeff_count, pool_);
    for (size_t i = 0; i < decomp_count; ++i)
    {
        auto &ct = destination[i];
        encrypt_zero_symmetric(prev_secret_key, context_, key_context_data.parms().parms_id(), true,
                               false, ct.data());
        for (size_t k = 0; k < base_p_size; ++k)
        {
            auto idx = i * base_p_size + k;
            if (idx >= base_q_size)
            {
                break;
            }
            multiply_poly_scalar_coeffmod(new_key[idx], coeff_count, p_mod_qi[idx].operand,
                                          base_q->base()[idx], temp);
            add_poly_coeffmod(ct[0][idx].begin(), temp, coeff_count, base_q->base()[idx],
                              ct[0][idx].begin());
        }
    }
}

void KSwitchGenHybrid::generate_one_level_key(const SecretKey &secret, ConstRNSIter source,
    const CrtContext::ContextData &level, vector<PublicKey> &destination) const
{
    const auto *rns = level.qp_rns_tool();
    const auto n = level.parms().degree();
    destination.resize(rns->decomp_count());
    auto temp = allocate_uint(n, pool_);
    for (std::size_t digit = 0; digit < destination.size(); ++digit) {
        auto &ct = destination[digit].data();
        const auto &part = rns->decomp(digit);
        const auto key_id = context_.crt_context()->key_context_data(level.parms().q().size())
                                ->parms().parms_id();
        if (part.base_start_idx() == part.base_last_idx())
        {
            ct.resize(context_, key_id, 2);
            std::fill_n(ct.data(), 2 * ct.coeff_modulus_size() * n, std::uint64_t{0});
            ct.is_ntt_form() = true;
            continue;
        }
        encrypt_zero_symmetric(secret, context_, key_id, true, false, ct);
        for (auto limb = part.base_start_idx(); limb < part.base_last_idx(); ++limb) {
            const auto &qi = rns->base_q()->base()[limb];
            multiply_poly_scalar_coeffmod(source[limb], n, rns->p_mod_qi()[limb].operand, qi, temp.get());
            add_poly_coeffmod(ct[0][limb].begin(), temp.get(), n, qi, ct[0][limb].begin());
        }
    }
}

void KSwitchHybrid::switch_key(const Ciphertext &encrypted, const KSwitchKeys &switch_keys,
                              Ciphertext &destination) const
{
    validate_switch_key(encrypted, switch_keys);
    // Decompose c1 before overwriting it. Evaluation keys remain borrowed,
    // including at the root where the bank owns all lower-level banks.
    destination = encrypted;
    switch_key_inplace(destination, destination[1], switch_keys, 0, pool_);
}

void KSwitchHybrid::apply_galois_inplace(Ciphertext &encrypted, uint32_t galois_elt,
                                         const GaloisKeys &galois_keys, MemoryPoolHandle pool) const
{
    if (galois_keys.parms_id() != context_.crt_context()->key_parms_id())
    {
        POSEIDON_THROW(invalid_argument_error,
                       "galois_keys is not valid for encryption parameters");
    }

    auto &context_data = *context_.crt_context()->get_context_data(encrypted.parms_id());
    auto &parms = context_data.parms();
    auto &coeff_modulus = context_data.coeff_modulus();
    size_t coeff_count = parms.degree();
    size_t coeff_modulus_size = coeff_modulus.size();
    size_t encrypted_size = encrypted.size();
    // Use key_context_data where permutation tables exist since previous runs.
    auto galois_tool = context_.crt_context()->galois_tool();

    // Size check
    if (!product_fits_in(coeff_count, coeff_modulus_size))
    {
        POSEIDON_THROW_LOGIC_ERROR("invalid parameters");
    }

    // Check if Galois key is generated or not.
    if (!galois_keys.has_key(galois_elt))
    {
        POSEIDON_THROW(invalid_argument_error, "Galois key not present");
    }

    uint64_t m = mul_safe(static_cast<uint64_t>(coeff_count), uint64_t(2));

    // Verify parameters
    if (!(galois_elt & 1) || unsigned_geq(galois_elt, m))
    {
        POSEIDON_THROW(invalid_argument_error, "Galois element is not valid");
    }
    if (encrypted_size > 2)
    {
        POSEIDON_THROW(invalid_argument_error, "encrypted size must be 2");
    }

    RNSPoly temp_poly(context_, encrypted.parms_id());
    auto temp = temp_poly[0];
    // POSEIDON_ALLOCATE_GET_RNS_ITER(temp, coeff_count, coeff_modulus_size, pool);

    // DO NOT CHANGE EXECUTION ORDER OF FOLLOWING SECTION
    // BEGIN: Apply Galois for each ciphertext
    // Execution order is sensitive, since apply_galois is not inplace!
    if (parms.scheme() == BFV)
    {
        // !!! DO NOT CHANGE EXECUTION ORDER!!!

        // First transform encrypted.data(0)
        auto encrypted_iter = iter(encrypted);
        galois_tool->apply_galois(encrypted_iter[0], coeff_modulus_size, galois_elt, coeff_modulus,
                                  temp);

        // Copy result to encrypted.data(0)
        set_poly(temp, coeff_count, coeff_modulus_size, encrypted.data(0));

        // Next transform encrypted.data(1)
        galois_tool->apply_galois(encrypted_iter[1], coeff_modulus_size, galois_elt, coeff_modulus,
                                  temp);
    }
    else if (parms.scheme() == CKKS || parms.scheme() == BGV)
    {
        // !!! DO NOT CHANGE EXECUTION ORDER!!!

        // First transform encrypted.data(0)
        auto encrypted_iter = iter(encrypted);
        galois_tool->apply_galois_ntt(encrypted_iter[0], coeff_modulus_size, galois_elt, temp);

        // Copy result to encrypted.data(0)
        set_poly(temp, coeff_count, coeff_modulus_size, encrypted.data(0));

        // Next transform encrypted.data(1)
        galois_tool->apply_galois_ntt(encrypted_iter[1], coeff_modulus_size, galois_elt, temp);
    }
    else
    {
        POSEIDON_THROW_LOGIC_ERROR("scheme not implemented");
    }

    // Wipe encrypted.data(1)
    set_zero_poly(coeff_count, coeff_modulus_size, encrypted.data(1));

    // END: Apply Galois for each ciphertext
    // REORDERING IS SAFE NOW

    // Calculate (temp * galois_keys[0], temp * galois_keys[1]) + (ct[0], 0)
    switch_key_inplace(encrypted, temp_poly, static_cast<const KSwitchKeys &>(galois_keys),
                       GaloisKeys::get_index(galois_elt), pool_);
}

void KSwitchHybrid::relinearize_internal(Ciphertext &encrypted, const RelinKeys &relin_keys,
                                         size_t destination_size, MemoryPoolHandle pool) const
{
    // Verify parameters.
    auto context_data_ptr = context_.crt_context()->get_context_data(encrypted.parms_id());
    if (!context_data_ptr)
    {
        POSEIDON_THROW(invalid_argument_error, "encrypted is not valid for encryption parameters");
    }
    if (relin_keys.parms_id() != context_.crt_context()->key_parms_id())
    {
        POSEIDON_THROW(invalid_argument_error, "relin_keys is not valid for encryption parameters");
    }

    size_t encrypted_size = encrypted.size();

    // Verify parameters.
    if (destination_size < 2 || destination_size > encrypted_size)
    {
        POSEIDON_THROW(
            invalid_argument_error,
            "destination_size must be at least 2 and less than or equal to current count");
    }
    if (relin_keys.size() < sub_safe(encrypted_size, size_t(2)))
    {
        POSEIDON_THROW(invalid_argument_error, "not enough relinearization keys");
    }

    // If encrypted is already at the desired level, return
    if (destination_size == encrypted_size)
    {
        return;
    }

    // Calculate number of relinearize_one_step calls needed
    size_t relins_needed = encrypted_size - destination_size;

    // Iterator pointing to the last component of encrypted
    auto encrypted_iter = iter(encrypted);
    encrypted_iter += encrypted_size - 1;

    for (auto i = 0; i < relins_needed; ++i)
    {
        this->switch_key_inplace(encrypted, encrypted[encrypted_size - 1 - i],
                                 static_cast<const KSwitchKeys &>(relin_keys),
                                 RelinKeys::get_index(encrypted_size - 1 - i), pool);
    }
    encrypted.resize(context_, context_data_ptr->parms().parms_id(), destination_size);
}

void KSwitchHybrid::switch_key_inplace(Ciphertext &encrypted, RNSPoly &poly,
                                       const KSwitchKeys &kswitch_keys, std::size_t key_index,
                                       MemoryPoolHandle pool) const
{
    auto parms_id = encrypted.parms_id();
    auto &context_data = *context_.crt_context()->get_context_data(parms_id);
    auto &parms = context_data.parms();
    auto scheme = parms.scheme();
    if (scheme == BFV && encrypted.is_ntt_form())
    {
        POSEIDON_THROW(invalid_argument_error, "BFV encrypted cannot be in NTT form");
    }
    if (scheme == CKKS && !encrypted.is_ntt_form())
    {
        POSEIDON_THROW(invalid_argument_error, "ckks encrypted must be in NTT form");
    }
    if (scheme == BGV && !encrypted.is_ntt_form())
    {
        POSEIDON_THROW(invalid_argument_error, "BGV encrypted must be in NTT form");
    }

    auto &key_context_data = *context_.crt_context()->key_context_data();
    auto &key_parms = key_context_data.parms();
    auto &key_modulus = key_context_data.coeff_modulus();
    auto coeff_count = context_data.parms().degree();
    auto ntt_table = context_.crt_context()->small_ntt_tables();
    auto encrypted_size = encrypted.size();
    auto rns_qp = context_data.qp_rns_tool();
    auto base_q = rns_qp->base_q();
    auto base_p = rns_qp->base_p();
    auto base_q_size = base_q->size();
    auto base_p_size = base_p->size();
    auto rns_p_offset = key_context_data.parms().q().size();
    auto decomp_count = rns_qp->decomp_count();
    auto &modulus_p = key_parms.p();

    RNSPoly c2_intt(context_, parms_id);

    if (scheme == CKKS || scheme == BGV)
    {
        c2_intt.copy(poly);
        c2_intt.dot_to_coeff();
    }
    else if (scheme == BFV)
    {
        c2_intt.copy(poly);
    }

    POSEIDON_ALLOCATE_GET_RNS_ITER(tmp1, coeff_count, base_p_size, pool);
    POSEIDON_ALLOCATE_GET_RNS_ITER(tmp2, coeff_count, base_p_size, pool);
    POSEIDON_ALLOCATE_GET_RNS_ITER(tmp3, coeff_count, base_p_size, pool);
    POSEIDON_ALLOCATE_GET_RNS_ITER(tmp4, coeff_count, base_p_size, pool);
    auto t_poly_prod(allocate_zero_poly_array(decomp_count, coeff_count, base_q_size, pool));
    auto t_poly_prod_p(allocate_zero_poly_array(decomp_count, coeff_count, base_p_size, pool));

    PolyIter t_poly_prod_iter(t_poly_prod.get(), coeff_count, base_q_size);
    PolyIter t_poly_prod_p_iter(t_poly_prod_p.get(), coeff_count, base_p_size);

    for (size_t i = 0; i < decomp_count; ++i)
    {
        const auto &part = rns_qp->decomp(i);
        const auto size = part.base_last_idx() - part.base_start_idx();
        if (size == 0) continue;
        cpu_hybrid::mod_up_digit(*rns_qp, c2_intt.const_poly_iter()[0], i,
                                  t_poly_prod_iter[i], t_poly_prod_p_iter[i], pool);
    }

    Ciphertext ciph_tmp, ciph_tmp2;
    ciph_tmp.resize(context_, parms_id, 2);
    ciph_tmp2.resize(context_, parms_id, 2);
    for (auto i = 0; i < decomp_count; ++i)
    {
        const auto &part = rns_qp->decomp(i);
        if (part.base_start_idx() == part.base_last_idx()) continue;
        const auto &keys = kswitch_keys.at_level(base_q_size).data(key_index)[i];
        const auto key_p_offset = keys[0].rns_num_q();
        for (size_t limb = 0; limb < base_q_size; ++limb)
        {
            // The digit's own Q residues are already present in source NTT form.
            if (scheme != BFV && limb >= part.base_start_idx() && limb < part.base_last_idx())
                std::copy_n(poly.data() + limb * coeff_count, coeff_count,
                            &t_poly_prod_iter[i][limb][0]);
            else
                ntt_negacyclic_harvey(t_poly_prod_iter[i][limb], ntt_table[limb]);
            for (size_t component = 0; component < 2; ++component)
            {
                auto *output = i == 0 ? ciph_tmp.data(component) + limb * coeff_count
                                     : ciph_tmp2.data(component) + limb * coeff_count;
                dyadic_product_coeffmod(t_poly_prod_iter[i][limb],
                    keys[component].const_poly_iter()[0][limb], coeff_count,
                    base_q->base()[limb], output);
                if (i != 0)
                {
                    auto *acc = ciph_tmp.data(component) + limb * coeff_count;
                    add_poly_coeffmod(acc, output, coeff_count, base_q->base()[limb], acc);
                }
            }
        }

        // rns_p
        for (auto j = 0; j < base_p_size; j++)
        {
            ntt_negacyclic_harvey(t_poly_prod_p_iter[i][j], ntt_table[j + rns_p_offset]);
        }
        if (i == 0)
        {
            for (auto j = 0; j < base_p_size; j++)
            {
                dyadic_product_coeffmod(t_poly_prod_p_iter[i][j],
                                        keys[0].const_poly_iter()[0][j + key_p_offset], coeff_count,
                                        modulus_p[j], tmp1[j]);
                dyadic_product_coeffmod(t_poly_prod_p_iter[i][j],
                                        keys[1].const_poly_iter()[0][j + key_p_offset], coeff_count,
                                        modulus_p[j], tmp2[j]);
            }
        }
        else
        {
            for (auto j = 0; j < base_p_size; j++)
            {
                dyadic_product_coeffmod(t_poly_prod_p_iter[i][j],
                                        keys[0].const_poly_iter()[0][j + key_p_offset], coeff_count,
                                        modulus_p[j], tmp3[j]);
                dyadic_product_coeffmod(t_poly_prod_p_iter[i][j],
                                        keys[1].const_poly_iter()[0][j + key_p_offset], coeff_count,
                                        modulus_p[j], tmp4[j]);
                add_poly_coeffmod(tmp1[j], tmp3[j], coeff_count, modulus_p[j], tmp1[j]);
                add_poly_coeffmod(tmp2[j], tmp4[j], coeff_count, modulus_p[j], tmp2[j]);
            }
        }
    }

    for (size_t i = 0; i < base_p_size; ++i)
    {
        inverse_ntt_negacyclic_harvey(tmp1[i], ntt_table[i + rns_p_offset]);
        inverse_ntt_negacyclic_harvey(tmp2[i], ntt_table[i + rns_p_offset]);
    }

    if (scheme == CKKS || (scheme == BGV && context_.parameters_literal()->dnum()))
    {
        const auto t = scheme == BGV ? parms.plain_modulus().value() : std::uint64_t{1};
        // Digit storage is no longer live after the product sum; reuse its Q scratch.
        cpu_hybrid::mod_down_ntt(*rns_qp, ciph_tmp[0].const_poly_iter()[0], tmp1,
            ciph_tmp[0].poly_iter()[0], ntt_table, t_poly_prod_iter[0], pool, t);
        cpu_hybrid::mod_down_ntt(*rns_qp, ciph_tmp[1].const_poly_iter()[0], tmp2,
            ciph_tmp[1].poly_iter()[0], ntt_table, t_poly_prod_iter[0], pool, t);
    }
    else
    {
        ciph_tmp[0].dot_to_coeff();
        ciph_tmp[1].dot_to_coeff();
        rns_qp->mod_down(ciph_tmp[0][0], tmp1, ciph_tmp[0][0], pool);
        rns_qp->mod_down(ciph_tmp[1][0], tmp2, ciph_tmp[1][0], pool);
        if (scheme == BGV)
        {
            ciph_tmp[0].coeff_to_dot();
            ciph_tmp[1].coeff_to_dot();
        }
    }

    encrypted[0].add(ciph_tmp[0], encrypted[0]);
    if (encrypted_size > 2)
    {
        encrypted[1].add(ciph_tmp[1], encrypted[1]);
    }
    else
    {
        encrypted[1].copy(ciph_tmp[1]);
    }
}
}  // namespace poseidon
