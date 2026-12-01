#include "poseidon/batchencoder.h"
#include "poseidon/decryptor.h"
#include "poseidon/encryptor.h"
#include "poseidon/factory/poseidon_factory.h"
#include "poseidon/keygenerator.h"
#include "poseidon/key/keyswitch_hybrid.h"
#include "poseidon/key/cpu_hybrid.h"
#include <random>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

using namespace poseidon;
constexpr std::uint32_t q_bit = 45, p_bit = 50, small_p_bit = 30, scale_bit = 35;
void require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}

template <class F> void rejected(F f)
{
    bool caught = false;
    try
    {
        f();
    }
    catch (const std::invalid_argument &)
    {
        caught = true;
    }
    require(caught, "invalid fixed-dnum configuration accepted");
}

// Compare the new CPU dataflow with the independent original RNS operations,
// bit for bit, including centered-CRT boundaries and in-place output.
void check_cpu_hybrid_kernels(const PoseidonContext &context,
                               const CrtContext::ContextData &level)
{
    using namespace util;
    const auto &rns = *level.qp_rns_tool();
    const auto n = level.parms().degree();
    const auto q = rns.base_q()->size(), p = rns.base_p()->size();
    const auto tables = context.crt_context()->small_ntt_tables();
    auto pool = MemoryManager::GetPool();
    std::mt19937_64 random(0x687962726964ULL + q);
    std::vector<std::uint64_t> q_coeff(q * n), p_coeff(p * n), q_ntt;
    for (std::size_t limb = 0; limb < q; ++limb)
        for (std::size_t i = 0; i < n; ++i)
            q_coeff[limb * n + i] = random() % rns.base_q()->base()[limb].value();
    auto half = allocate_uint(p, pool);
    right_shift_uint(rns.base_p()->base_prod(), 1, p, half.get());
    for (std::size_t limb = 0; limb < p; ++limb)
    {
        const auto &pi = rns.base_p()->base()[limb];
        for (std::size_t i = 0; i < n; ++i)
            p_coeff[limb * n + i] = random() % pi.value();
        p_coeff[limb * n] = 0;
        p_coeff[limb * n + 1] = pi.value() - 1;
        p_coeff[limb * n + 2] = modulo_uint(half.get(), p, pi);
        p_coeff[limb * n + 3] = add_uint_mod(p_coeff[limb * n + 2], 1, pi);
    }
    for (std::size_t digit = 0; digit < rns.decomp_count(); ++digit)
    {
        std::vector<std::uint64_t> expected_q(q * n), expected_p(p * n), actual_q(q * n), actual_p(p * n);
        const auto &part = rns.decomp(digit);
        const auto width = part.base_last_idx() - part.base_start_idx();
        RNSIter ref_q(expected_q.data(), n), ref_p(expected_p.data(), n);
        if (width)
        {
            rns.mod_up_copy_q(ConstRNSIter(q_coeff.data(), n), digit, ref_q, pool);
            if (width == 1)
            {
                rns.mod_up_from_one_base_q(ref_q, digit, pool);
                rns.mod_up_from_one_base_p(ref_q, digit, ref_p, pool);
            }
            else
            {
                rns.mod_up_base_q(ref_q, digit, pool);
                rns.mod_up_base_p(ref_q, digit, ref_p, pool);
            }
        }
        cpu_hybrid::mod_up_digit(rns, ConstRNSIter(q_coeff.data(), n), digit,
            RNSIter(actual_q.data(), n), RNSIter(actual_p.data(), n), pool);
        require(actual_q == expected_q && actual_p == expected_p,
                "batched ModUp differs from original converter residues");
    }
    q_ntt = q_coeff;
    for (std::size_t limb = 0; limb < q; ++limb)
        ntt_negacyclic_harvey(q_ntt.data() + limb * n, tables[limb]);
    for (std::uint64_t t : {std::uint64_t{1}, std::uint64_t{65537}})
    {
        std::vector<std::uint64_t> expected(q * n), actual(q * n), correction(q * n);
        rns.mod_down_centered(ConstRNSIter(q_coeff.data(), n), ConstRNSIter(p_coeff.data(), n),
                               RNSIter(expected.data(), n), pool, t);
        for (std::size_t limb = 0; limb < q; ++limb)
            ntt_negacyclic_harvey(expected.data() + limb * n, tables[limb]);
        cpu_hybrid::mod_down_ntt(rns, ConstRNSIter(q_ntt.data(), n), ConstRNSIter(p_coeff.data(), n),
            RNSIter(actual.data(), n), tables, RNSIter(correction.data(), n), pool, t);
        require(actual == expected, "NTT ModDown differs from centered coefficient oracle");
        actual = q_ntt;
        cpu_hybrid::mod_down_ntt(rns, ConstRNSIter(actual.data(), n), ConstRNSIter(p_coeff.data(), n),
            RNSIter(actual.data(), n), tables, RNSIter(correction.data(), n), pool, t);
        require(actual == expected, "in-place NTT ModDown differs from oracle");
    }
}

void run(std::uint32_t dnum, std::vector<std::uint32_t> q_bits,
         std::vector<std::uint32_t> p_bits, std::uint32_t encoding_scale_bits = scale_bit,
         bool adaptive = false)
{
    ParametersLiteral p{CKKS, 12, 11, encoding_scale_bits, 64, 0, 0, {}, {}, sec_level_type::none};
    p.set_log_modulus(q_bits, p_bits);
    const auto legacy_id = p.parms_id();
    p.set_dnum(dnum);
    const auto fixed_id = p.parms_id();
    if (adaptive) {
        p.set_adaptive_dnum();
        require(p.dnum() == dnum && p.parms_id() != fixed_id, "adaptive plan identity");
        const auto plan_id = p.parms_id();
        auto alternate = p.dnum_schedule();
        alternate[5] = 3;
        auto changed = p;
        changed.set_dnum_schedule(alternate);
        require(changed.parms_id() != plan_id, "different adaptive schedules share an identity");
        changed.set_dnum(dnum);
        require(!changed.adaptive_dnum() && changed.parms_id() == fixed_id, "fixed policy reset");
        rejected([&] { p.set_dnum_schedule({1}); });
        alternate[0] = 0;
        rejected([&] { p.set_dnum_schedule(alternate); });
        alternate = p.dnum_schedule(); alternate.back() = 1;
        rejected([&] { p.set_dnum_schedule(alternate); });
        require(p.parms_id() == plan_id, "rejected plan changed parameters");
    }
    require(p.parms_id() != legacy_id, "fixed dnum missing from parameter identity");
    std::stringstream parameter_stream;
    p.save(parameter_stream, compr_mode_type::none);
    require(static_cast<std::size_t>(parameter_stream.str().size()) <=
                p.save_size(compr_mode_type::none),
            "parameter save_size underestimated");
    ParametersLiteral restored;
    restored.load(parameter_stream);
    require(restored.dnum() == dnum && restored.parms_id() == p.parms_id() &&
            restored.dnum_schedule() == p.dnum_schedule(), "parameter roundtrip");
    PoseidonContext context(restored, false);
    require(context.key_switch_variant() == HYBRID, "explicit dnum did not select HYBRID");
    auto evaluator = PoseidonFactory::get_instance()->create_ckks_evaluator(context);
    KeyGenerator keygen(context);
    PublicKey pk;
    RelinKeys rk;
    GaloisKeys gk;
    keygen.create_public_key(pk);
    keygen.create_relin_keys(rk);
    keygen.create_galois_keys(std::vector<int>{1, -1, 0}, gk);
    KeyGenerator target_keygen(context);
    auto switch_keys = keygen.create_switch_key(keygen.secret_key(), target_keygen.secret_key());
    KSwitchHybrid switcher(context);
    Decryptor target_decryptor(context, target_keygen.secret_key());
    std::stringstream key_stream;
    rk.save(key_stream, compr_mode_type::none);
    require(static_cast<std::size_t>(key_stream.str().size()) <=
                rk.save_size(compr_mode_type::none),
            "key save_size underestimated");
    RelinKeys loaded_rk;
    loaded_rk.load(context, key_stream);
    rk = loaded_rk; // copy assignment must preserve all level banks
    std::stringstream galois_stream;
    gk.save(galois_stream, compr_mode_type::none);
    GaloisKeys loaded_gk;
    loaded_gk.load(context, galois_stream);
    gk = loaded_gk;
    if (adaptive) {
        auto changed = p;
        auto alternate = p.dnum_schedule(); alternate[5] = 3;
        changed.set_dnum_schedule(alternate);
        PoseidonContext other_context(changed, false);
        std::stringstream mismatched_keys;
        rk.save(mismatched_keys, compr_mode_type::none);
        rejected([&] { RelinKeys invalid; invalid.load(other_context, mismatched_keys); });
    }
    CKKSEncoder encoder(context);
    Encryptor encryptor(context, pk);
    Decryptor decryptor(context, keygen.secret_key());
    std::vector<std::complex<double>> values(p.slot());
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = {double(i % 19) / 30, double(i % 7) / 40};
    Plaintext plain;
    encoder.encode(values, std::pow(2.0, encoding_scale_bits), plain);
    Ciphertext source;
    encryptor.encrypt(plain, source);
    auto check = [&](const Ciphertext &ct, const std::vector<std::complex<double>> &expected) {
        Plaintext pt;
        std::vector<std::complex<double>> actual;
        decryptor.decrypt(ct, pt);
        encoder.decode(pt, actual);
        require(actual.size() == expected.size(), "decoded size");
        double error = 0;
        for (std::size_t i = 0; i < actual.size(); ++i)
            error = std::max(error, std::abs(actual[i] - expected[i]));
        if (!(error < 0.003))
            throw std::runtime_error("fixed-dnum arithmetic error: " + std::to_string(error));
    };
    check(source, values);
    const Ciphertext root_source = source;
    CpuHoistWorkspace workspace;
    CpuPreparedRotationSource prepared;
    std::size_t previous_p = p_bits.size();
    bool saw_p_growth = false, saw_dnum_change = false;
    for (auto level = context.crt_context()->first_context_data(); level;
         level = level->next_context_data())
    {
        const auto *rns = level->qp_rns_tool();
        const auto q = level->parms().q().size(), active_p = rns->base_p()->size();
        const auto level_dnum = p.dnum_at(q);
        if (adaptive) {
            const auto compact = context.crt_context()->key_context_data(q);
            std::stringstream compact_stream;
            compact->parms().save(compact_stream, compr_mode_type::none);
            ParametersLiteral loaded;
            loaded.load(compact_stream);
            require(loaded.parms_id() == compact->parms_id() && loaded.dnum_at(q) == level_dnum,
                    "compact adaptive parameters lost plan on serialization");
        }
        check_cpu_hybrid_kernels(context, *level);
        require(context.parameters_literal()->dnum() == dnum && level->parms().dnum() == dnum,
                "configured dnum changed during evaluation");
        require(rns->decomp_count() == level_dnum, "wrong level dnum");
        if (!adaptive) require(active_p <= previous_p, "P chain increased during level drop");
        else {
            saw_p_growth |= active_p > previous_p;
            saw_dnum_change |= level_dnum != dnum;
            require(level_dnum == (q + p_bits.size() - 1) / p_bits.size(), "adaptive minimum dnum");
            require(active_p == (q + level_dnum - 1) / level_dnum, "adaptive P prefix");
        }
        previous_p = active_p;
        std::size_t next = 0;
        for (std::size_t digit = 0; digit < level_dnum; ++digit)
        {
            const auto &part = rns->decomp(digit);
            require(part.base_start_idx() == next, "partition has a gap or overlap");
            next = part.base_last_idx();
        }
        require(next == q, "partition does not cover Q");
        for (const KSwitchKeys *keys : {static_cast<const KSwitchKeys *>(&rk),
                                        static_cast<const KSwitchKeys *>(&gk),
                                        static_cast<const KSwitchKeys *>(&switch_keys)})
        {
            const auto &bank = keys->at_level(q);
            require(bank.active_q_count() == q && bank.active_p_count() == active_p,
                    "selected key bank does not match the active Q/P level");
            for (const auto &row : bank.data())
            {
                if (row.empty()) continue;
                require(row.size() == level_dnum, "key has wrong level dnum");
                for (const auto &digit : row)
                {
                    const auto &ct = digit.data();
                    require(ct[0].rns_num_q() == q && ct[0].rns_num_p() == active_p,
                            "evaluation key did not use the current Q/P basis");
                    require(ct.coeff_modulus_size() == q + active_p, "key bank allocation size");
                    require(context.crt_context()->get_context_data(ct.parms_id()) != nullptr,
                            "compact key parameters not registered");
                }
            }
        }
        require(level->chain_index() == q - 1, "compact keys changed ciphertext chain indices");
        for (bool alias : {false, true})
        {
            Ciphertext switched;
            if (alias)
            {
                switched = source;
                switcher.switch_key(switched, switch_keys, switched);
            }
            else switcher.switch_key(source, switch_keys, switched);
            Plaintext switched_plain;
            std::vector<std::complex<double>> actual;
            target_decryptor.decrypt(switched, switched_plain);
            encoder.decode(switched_plain, actual);
            require(switched.parms_id() == source.parms_id() && switched.scale() == source.scale(),
                    "secret switch changed level or scale");
            for (std::size_t i = 0; i < actual.size(); ++i)
                require(std::abs(actual[i] - values[i]) < 0.003,
                        "secret switch to a different key failed");
        }
        if (q > 1 && level->total_coeff_modulus_bit_count() > 2 * encoding_scale_bits)
        {
            Ciphertext product;
            evaluator->multiply_relin(source, source, product, rk);
            auto squared = values;
            for (auto &x : squared)
                x *= x;
            check(product, squared);
            Ciphertext rescaled;
            evaluator->rescale(product, rescaled);
            check(rescaled, squared);
        }
        std::vector<Ciphertext> rotated;
        evaluator->rotate_many_hoisted(source, {1, -1, 0}, gk, workspace, rotated);
        const auto *previous_lazy = std::getenv("POSEIDON_HOIST_LAZY_REDUCTION");
        const bool had_lazy = previous_lazy != nullptr;
        const std::string saved_lazy = previous_lazy ? previous_lazy : "";
        setenv("POSEIDON_HOIST_LAZY_REDUCTION", "0", 1);
        CpuHoistWorkspace reference_workspace;
        std::vector<Ciphertext> reference_rotations;
        evaluator->rotate_many_hoisted(source, {1, -1, 0}, gk,
                                       reference_workspace, reference_rotations);
        if (had_lazy) setenv("POSEIDON_HOIST_LAZY_REDUCTION", saved_lazy.c_str(), 1);
        else unsetenv("POSEIDON_HOIST_LAZY_REDUCTION");
        for (std::size_t i = 0; i < rotated.size(); ++i)
            require(std::equal(rotated[i].data(), rotated[i].data() + 2 * q * p.degree(),
                               reference_rotations[i].data()),
                    "fused hoist changed ciphertext words");
        require(workspace.source_hoist.dnum == level_dnum, "wrong hoisted level dnum");
        require(workspace.source_hoist.p_count == active_p, "hoisted P did not shrink");
        auto expected = values;
        std::rotate(expected.begin(), expected.begin() + 1, expected.end());
        check(rotated[0], expected);
        std::rotate(expected.begin(), expected.end() - 2, expected.end());
        check(rotated[1], expected);
        check(rotated[2], values);
        Ciphertext ordinary;
        evaluator->rotate(source, ordinary, 1, gk);
        std::rotate(expected.begin(), expected.begin() + 2, expected.end());
        check(ordinary, expected);
        evaluator->prepare_hoisted_rotations(source, prepared, 2);
        evaluator->rotate_many_prepared(prepared, {1}, gk, workspace, rotated);
        check(rotated[0], expected);
        std::cout << (adaptive ? "adaptive " : "fixed ") << "dnum=" << level_dnum
                  << " q=" << q << " p=" << active_p << " passed\n";
        if (q > 1)
            evaluator->drop_modulus_to_next(source, source);
    }
    if (adaptive) require(saw_p_growth && saw_dnum_change, "adaptive transition was not exercised");
    // Reuse the same buffers on ascent, as a bootstrap does after ModRaise.
    std::vector<Ciphertext> raised_rotations;
    auto rotated_values = values;
    std::rotate(rotated_values.begin(), rotated_values.begin() + 1, rotated_values.end());
    evaluator->rotate_many_hoisted(root_source, {1}, gk, workspace, raised_rotations);
    require(workspace.source_hoist.dnum == dnum, "hoisted dnum did not return to the root plan");
    check(raised_rotations[0], rotated_values);
    evaluator->prepare_hoisted_rotations(root_source, prepared, 2);
    evaluator->rotate_many_prepared(prepared, {1}, gk, workspace, raised_rotations);
    check(raised_rotations[0], rotated_values);
}

template <class Evaluator> void run_integer_levels(PoseidonContext &context, Evaluator &evaluator)
{
    KeyGenerator keygen(context);
    PublicKey pk;
    RelinKeys rk;
    GaloisKeys gk;
    keygen.create_public_key(pk);
    keygen.create_relin_keys(rk);
    keygen.create_galois_keys(std::vector<int>{1, -1}, gk);
    BatchEncoder encoder(context);
    Encryptor encryptor(context, pk);
    Decryptor decryptor(context, keygen.secret_key());
    std::vector<std::uint64_t> values(context.parameters_literal()->degree());
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = i % 17;
    Plaintext pt;
    encoder.encode(values, pt);
    Ciphertext source;
    encryptor.encrypt(pt, source);
    for (auto level = context.crt_context()->first_context_data(); level;
         level = level->next_context_data())
    {
        Ciphertext product, rotated, restored;
        evaluator.multiply_relin(source, source, product, rk);
        decryptor.decrypt(product, pt);
        std::vector<std::uint64_t> actual;
        encoder.decode(pt, actual);
        auto expected = values;
        for (auto &x : expected)
            x = x * x % 65537;
        if (actual != expected)
            throw std::runtime_error("fixed-dnum integer relinearization scheme=" +
                                     std::to_string(context.parameters_literal()->scheme()) +
                                     " q=" + std::to_string(level->parms().q().size()));
        evaluator.rotate_row(source, rotated, 1, gk);
        evaluator.rotate_row(rotated, restored, -1, gk);
        decryptor.decrypt(restored, pt);
        encoder.decode(pt, actual);
        require(actual == values, "fixed-dnum integer rotations");
        if (level->next_context_data())
            evaluator.drop_modulus_to_next(source, source);
    }
}

void run_integer(SchemeType scheme)
{
    ParametersLiteral p{scheme, 12, 11, 0, 64, 0, 65537, {}, {}, sec_level_type::none};
    // Keep a 60-bit bottom prime so BFV's final-level product has enough noise budget.
    p.set_log_modulus({60, 45, 45, 45, 45}, {60, 60});
    p.set_dnum(3);
    PoseidonContext context(p, false);
    if (scheme == BFV)
    {
        auto evaluator = PoseidonFactory::get_instance()->create_bfv_evaluator(context);
        run_integer_levels(context, *evaluator);
    }
    else
    {
        auto evaluator = PoseidonFactory::get_instance()->create_bgv_evaluator(context);
        run_integer_levels(context, *evaluator);
    }
}

int main()
{
    try
    {
        PoseidonFactory::get_instance()->set_device_type(DEVICE_SOFTWARE);
        run(3, std::vector<std::uint32_t>(7, q_bit), std::vector<std::uint32_t>(3, p_bit));
        run(3, std::vector<std::uint32_t>(4, q_bit), std::vector<std::uint32_t>(4, small_p_bit));
        run(1, std::vector<std::uint32_t>(3, q_bit), std::vector<std::uint32_t>(3, p_bit));
        run(3, std::vector<std::uint32_t>(3, q_bit), {p_bit});
        // Match ResNet20's mixed-width chain. At the bottom two Q primes,
        // a square at scale 2^35 exceeds Q; rotations/switching remain checked.
        std::vector<std::uint32_t> resnet_q{38, 25, 24, 24};
        resnet_q.insert(resnet_q.end(), 15, 38);
        run(4, resnet_q, std::vector<std::uint32_t>(5, 40));
        run(4, resnet_q, std::vector<std::uint32_t>(5, 40), scale_bit, true);
        run_integer(BFV);
        run_integer(BGV);
        // Prime counts alone are insufficient when P primes are narrower.
        ParametersLiteral narrow_p{CKKS, 12, 11, scale_bit, 64, 0, 0, {}, {}, sec_level_type::none};
        narrow_p.set_log_modulus({45, 45, 45}, {30, 30, 30, 30});
        narrow_p.set_adaptive_dnum();
        require(narrow_p.dnum_schedule() == std::vector<std::uint32_t>({1, 1, 2}),
                "adaptive plan ignored exact digit product bounds");
        PoseidonContext narrow_context(narrow_p, false);
        for (auto level = narrow_context.crt_context()->first_context_data(); level;
             level = level->next_context_data())
        {
            const auto q = level->parms().q().size();
            // Three 30-bit primes have the same nominal width as two 45-bit
            // primes, but their actual product here is slightly smaller.
            require(level->qp_rns_tool()->base_p()->size() == (q == 1 ? 2 : 4),
                    "adaptive P prefix ignored exact products");
        }
        ParametersLiteral p{CKKS, 12, 11, scale_bit, 64, 0, 0, {}, {}, sec_level_type::none};
        p.set_log_modulus({45, 45, 45}, {p_bit});
        p.set_dnum(1);
        rejected([&] { PoseidonContext c(p, false); });
        p.set_dnum(4);
        rejected([&] { PoseidonContext c(p, false); });
        p.set_log_modulus({20, 20, 45, 45, 20, 20, 20}, {30, 30, 30, 30});
        p.set_dnum(3);
        PoseidonContext mixed(p, false);
        std::size_t last_p = 4;
        for (auto level = mixed.crt_context()->first_context_data(); level;
             level = level->next_context_data())
        {
            const auto count = level->qp_rns_tool()->base_p()->size();
            require(count <= last_p, "mixed-width P chain grew");
            last_p = count;
        }
        p.set_dnum(0);
        std::stringstream stream;
        p.save(stream, compr_mode_type::none);
        ParametersLiteral legacy;
        legacy.load(stream);
        require(legacy.dnum() == 0 && legacy.parms_id() == p.parms_id(),
                "legacy parameter roundtrip");
        std::cout << "fixed-dnum CPU tests passed\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
