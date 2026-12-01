#include "keyswitch_hybrid.h"
#include "cpu_hybrid.h"
#include "poseidon/evaluator/evaluator_ckks_base.h"
#include <future>
#include <cstdlib>

#include <algorithm>
#include <stdexcept>

namespace poseidon {
namespace {
using namespace util;

void hoist_decompose_modup_ntt(const PoseidonContext &context,
                               const Ciphertext &source,
                               CpuHoistedDecomposition &hoisted,
                               std::vector<std::uint64_t> &source_coeff_q,
                               MemoryPoolHandle pool, unsigned workers = 1) {
  const auto data = context.crt_context()->get_context_data(source.parms_id());
  const auto *rns = data->qp_rns_tool();
  const std::size_t n = data->parms().degree();
  const auto q = rns->base_q()->size();
  const auto p = rns->base_p()->size();
  const auto p_offset =
      context.crt_context()->key_context_data()->parms().q().size();
  const auto tables = context.crt_context()->small_ntt_tables();
  hoisted.parms_id = source.parms_id();
  hoisted.degree = n;
  hoisted.q_count = q;
  hoisted.p_count = p;
  hoisted.dnum = rns->decomp_count();
  hoisted.digits_q_ntt.resize(mul_safe(hoisted.dnum, q, n));
  hoisted.digits_p_ntt.resize(mul_safe(hoisted.dnum, p, n));
  source_coeff_q.assign(source.data(1), source.data(1) + q * n);
  for (std::size_t limb = 0; limb < q; ++limb) {
    inverse_ntt_negacyclic_harvey(source_coeff_q.data() + limb * n,
                                  tables[limb]);
  }

  auto prepare_digit = [&](std::size_t digit, MemoryPoolHandle pool) {
    RNSIter digit_q(hoisted.digits_q_ntt.data() + digit * q * n, n);
    RNSIter digit_p(hoisted.digits_p_ntt.data() + digit * p * n, n);
    const auto begin = rns->decomp(digit).base_start_idx();
    const auto end = rns->decomp(digit).base_last_idx();
    if (begin == end) {
      set_zero_uint(q * n, hoisted.digits_q_ntt.data() + digit * q * n);
      set_zero_uint(p * n, hoisted.digits_p_ntt.data() + digit * p * n);
      return;
    }
    cpu_hybrid::mod_up_digit(*rns, ConstRNSIter(source_coeff_q.data(), n),
                              digit, digit_q, digit_p, pool);
    for (std::size_t limb = 0; limb < q; ++limb) {
      if (limb >= begin && limb < end) {
        // These residues already exist in source NTT form.
        set_uint(source.data(1) + limb * n, n, digit_q[limb]);
      } else {
        ntt_negacyclic_harvey(digit_q[limb], tables[limb]);
      }
    }
    for (std::size_t limb = 0; limb < p; ++limb) {
      ntt_negacyclic_harvey(digit_p[limb], tables[p_offset + limb]);
    }
  };
  workers = std::max(1u, std::min<unsigned>(workers, hoisted.dnum));
  if (workers == 1) {
    for (std::size_t d = 0; d < hoisted.dnum; ++d)
      prepare_digit(d, pool);
  } else {
    std::vector<std::future<void>> futures;
    for (unsigned w = 0; w < workers; ++w)
      futures.emplace_back(std::async(std::launch::async, [&, w] {
        auto local_pool = MemoryPoolHandle::New();
        for (std::size_t d = w; d < hoisted.dnum; d += workers)
          prepare_digit(d, local_pool);
      }));
    for (auto &f : futures)
      f.get();
  }
}

void validate_direct_key(const GaloisKeys &keys, std::uint32_t elt,
                         std::size_t n, std::size_t q, std::size_t p,
                         std::size_t dnum) {
  const auto &digits = keys.at_level(q).data(GaloisKeys::get_index(elt));
  if (digits.size() < dnum) {
    throw std::invalid_argument("hoisted rotation: too few key digits");
  }
  for (std::size_t digit = 0; digit < dnum; ++digit) {
    const auto &key = digits[digit].data();
    if (key.size() != 2 || key.poly_modulus_degree() != n ||
        key[0].rns_num_q() < q || key[0].rns_num_p() < p || !key.is_ntt_form()) {
      throw std::invalid_argument("hoisted rotation: incompatible key shape");
    }
  }
}

void keyswitch_multsum_no_moddown(const PoseidonContext &context,
                                  const GaloisKeys &keys, std::uint32_t elt,
                                  const CpuHoistedDecomposition &hoisted,
                                  CpuHoistWorkspace &workspace) {
  const auto n = hoisted.degree;
  const auto q = hoisted.q_count;
  const auto p = hoisted.p_count;
  const auto data = context.crt_context()->get_context_data(hoisted.parms_id);
  const auto &moduli_q = data->parms().q();
  const auto &moduli_p = context.crt_context()->key_context_data()->parms().p();
  const auto galois = context.crt_context()->galois_tool();
  const auto &key_digits = keys.at_level(q).data(GaloisKeys::get_index(elt));
  workspace.permuted_q.resize(q * n);
  workspace.permuted_p.resize(p * n);
  workspace.accumulator_q.resize(2 * q * n);
  workspace.accumulator_p.resize(2 * p * n);
  // Canonical NTT residues are below 2^60. Up to 256 products sum
  // strictly below 2^128; reduce once per coefficient, rather than once
  // per decomposition digit. Wider moduli/digit counts retain the old path.
  const char* lazy_env=std::getenv("POSEIDON_HOIST_LAZY_REDUCTION");
  bool lazy=(!lazy_env || std::string(lazy_env)!="0") && hoisted.dnum<=256;
  for(const auto& modulus:moduli_q)lazy=lazy && modulus.bit_count()<=60;
  for(const auto& modulus:moduli_p)lazy=lazy && modulus.bit_count()<=60;
  workspace.product.resize(lazy ? 4*(q+p)*n : n);

  for (std::size_t digit = 0; digit < hoisted.dnum; ++digit) {
    const auto &part = data->qp_rns_tool()->decomp(digit);
    if (part.base_start_idx() == part.base_last_idx()) continue;
    const auto p_offset = key_digits[digit].data()[0].rns_num_q();
    galois->apply_galois_ntt(
        ConstRNSIter(hoisted.digits_q_ntt.data() + digit * q * n, n), q, elt,
        RNSIter(workspace.permuted_q.data(), n));
    galois->apply_galois_ntt(
        ConstRNSIter(hoisted.digits_p_ntt.data() + digit * p * n, n), p, elt,
        RNSIter(workspace.permuted_p.data(), n));
    for (std::size_t component = 0; component < 2; ++component) {
      const auto *key = key_digits[digit].data().data(component);
      if(lazy){
        for(std::size_t limb=0;limb<q+p;++limb){
          const auto* left=limb<q ? workspace.permuted_q.data()+limb*n
                                  : workspace.permuted_p.data()+(limb-q)*n;
          const auto* right=key+(limb<q ? limb : p_offset+limb-q)*n;
          auto* wide=workspace.product.data()+2*(component*(q+p)+limb)*n;
          for(std::size_t i=0;i<n;++i){
            unsigned __int128 value=static_cast<unsigned __int128>(left[i])*right[i];
            if(digit)value+=(static_cast<unsigned __int128>(wide[2*i+1])<<64)|wide[2*i];
            wide[2*i]=static_cast<std::uint64_t>(value);
            wide[2*i+1]=static_cast<std::uint64_t>(value>>64);
          }
        }
        continue;
      }
      for (std::size_t limb = 0; limb < q; ++limb) {
        auto *acc = workspace.accumulator_q.data() + (component * q + limb) * n;
        auto *product = digit == 0 ? acc : workspace.product.data();
        dyadic_product_coeffmod(workspace.permuted_q.data() + limb * n,
                                key + limb * n, n, moduli_q[limb], product);
        if (digit != 0) {
          add_poly_coeffmod(acc, product, n, moduli_q[limb], acc);
        }
      }
      for (std::size_t limb = 0; limb < p; ++limb) {
        auto *acc = workspace.accumulator_p.data() + (component * p + limb) * n;
        auto *product = digit == 0 ? acc : workspace.product.data();
        dyadic_product_coeffmod(workspace.permuted_p.data() + limb * n,
                                key + (p_offset + limb) * n, n, moduli_p[limb],
                                product);
        if (digit != 0) {
          add_poly_coeffmod(acc, product, n, moduli_p[limb], acc);
        }
      }
    }
  }
  if(lazy){
    for(std::size_t component=0;component<2;++component)
      for(std::size_t limb=0;limb<q+p;++limb){
        const auto& modulus=limb<q?moduli_q[limb]:moduli_p[limb-q];
        auto* output=limb<q?workspace.accumulator_q.data()+(component*q+limb)*n
                            :workspace.accumulator_p.data()+(component*p+limb-q)*n;
        const auto* wide=workspace.product.data()+2*(component*(q+p)+limb)*n;
        for(std::size_t i=0;i<n;++i)output[i]=barrett_reduce_128(wide+2*i,modulus);
      }
  }
  ++workspace.last_counts.key_switch_count;
}

void moddown_qp_ciphertext_to_q(const PoseidonContext &context,
                                const CpuHoistedDecomposition &hoisted,
                                CpuHoistWorkspace &workspace,
                                Ciphertext &destination,
                                MemoryPoolHandle pool) {
  const auto n = hoisted.degree;
  const auto q = hoisted.q_count;
  const auto p = hoisted.p_count;
  const auto data = context.crt_context()->get_context_data(hoisted.parms_id);
  const auto p_offset =
      context.crt_context()->key_context_data()->parms().q().size();
  const auto tables = context.crt_context()->small_ntt_tables();
  destination.resize(context, hoisted.parms_id, 2);
  for (std::size_t component = 0; component < 2; ++component) {
    auto *acc_q = workspace.accumulator_q.data() + component * q * n;
    auto *acc_p = workspace.accumulator_p.data() + component * p * n;
    for (std::size_t limb = 0; limb < p; ++limb) {
      inverse_ntt_negacyclic_harvey(acc_p + limb * n, tables[p_offset + limb]);
    }
    if (context.parameters_literal()->scheme() == CKKS) {
      cpu_hybrid::mod_down_ntt(*data->qp_rns_tool(), ConstRNSIter(acc_q, n),
          ConstRNSIter(acc_p, n), RNSIter(destination.data(component), n), tables,
          RNSIter(workspace.permuted_q.data(), n), pool);
    } else {
      for (std::size_t limb = 0; limb < q; ++limb)
        inverse_ntt_negacyclic_harvey(acc_q + limb * n, tables[limb]);
      data->qp_rns_tool()->mod_down(ConstRNSIter(acc_q, n), ConstRNSIter(acc_p, n),
                                   RNSIter(destination.data(component), n), pool);
      for (std::size_t limb = 0; limb < q; ++limb)
        ntt_negacyclic_harvey(destination.data(component) + limb * n, tables[limb]);
    }
  }
  destination.is_ntt_form() = true;
  ++workspace.last_counts.moddown_count;
}
} // namespace

void KSwitchBase::rotate_many_hoisted(
    const Ciphertext &encrypted, const std::vector<int> &steps,
    const GaloisKeys &galois_keys, CpuHoistWorkspace &workspace,
    std::vector<Ciphertext> &destination) const {
  workspace.last_counts = {};
  std::vector<Ciphertext> result(steps.size());
  for (std::size_t i = 0; i < steps.size(); ++i) {
    if (steps[i] == 0) {
      result[i] = encrypted;
    } else {
      rotate(encrypted, result[i], steps[i], galois_keys);
      ++workspace.last_counts.fallback_rotation_count;
    }
  }
  // Commit only after the batch finishes; encrypted may refer into destination.
  destination = std::move(result);
}

void KSwitchHybrid::rotate_many_hoisted(
    const Ciphertext &encrypted, const std::vector<int> &steps,
    const GaloisKeys &galois_keys, CpuHoistWorkspace &workspace,
    std::vector<Ciphertext> &destination) const {
  workspace.last_counts = {};
  if (steps.empty()) {
    destination.clear();
    return;
  }
  const auto data =
      context_.crt_context()->get_context_data(encrypted.parms_id());
  if (!data || data->parms().scheme() != CKKS || !encrypted.is_ntt_form() ||
      encrypted.size() != 2 ||
      encrypted.poly_modulus_degree() != data->parms().degree() ||
      encrypted.coeff_modulus_size() != data->parms().q().size()) {
    throw std::invalid_argument(
        "hoisted rotation requires a size-2 Q-basis CKKS NTT ciphertext");
  }
  const auto n = data->parms().degree();
  const auto q = data->parms().q().size();
  const auto p = data->qp_rns_tool()->base_p()->size();
  const auto key_q_count =
      context_.crt_context()->key_context_data()->parms().q().size();
  const auto galois = context_.crt_context()->galois_tool();
  std::vector<std::uint32_t> direct_elts(steps.size(), 0);
  bool need_hoist = false;
  for (std::size_t i = 0; i < steps.size(); ++i) {
    if (steps[i] == 0)
      continue;
    const auto slots = static_cast<std::int64_t>(n / 2);
    if (static_cast<std::int64_t>(steps[i]) <= -slots ||
        static_cast<std::int64_t>(steps[i]) >= slots) {
      throw std::invalid_argument("hoisted rotation: step count too large");
    }
    if (galois_keys.parms_id() != context_.crt_context()->key_parms_id()) {
      throw std::invalid_argument("hoisted rotation: incompatible Galois keys");
    }
    const auto elt = galois->get_elt_from_step(steps[i]);
    if (galois_keys.has_key(elt)) {
      validate_direct_key(galois_keys, elt, n, q, p, data->qp_rns_tool()->decomp_count());
      direct_elts[i] = elt;
      need_hoist = true;
    }
  }
  if (need_hoist) {
    hoist_decompose_modup_ntt(context_, encrypted, workspace.source_hoist,
                              workspace.source_coeff_q, pool_);
    ++workspace.last_counts.source_decompose_count;
  }
  std::vector<Ciphertext> result(steps.size());
  for (std::size_t i = 0; i < steps.size(); ++i) {
    if (steps[i] == 0) {
      result[i] = encrypted;
    } else if (direct_elts[i] == 0) {
      // A composed NAF rotation changes c1 at each step and cannot reuse
      // the original source decomposition across its intermediate values.
      rotate(encrypted, result[i], steps[i], galois_keys);
      ++workspace.last_counts.fallback_rotation_count;
    } else {
      keyswitch_multsum_no_moddown(context_, galois_keys, direct_elts[i],
                                   workspace.source_hoist, workspace);
      moddown_qp_ciphertext_to_q(context_, workspace.source_hoist, workspace,
                                 result[i], pool_);
      galois->apply_galois_ntt(ConstRNSIter(encrypted.data(0), n), q,
                               direct_elts[i],
                               RNSIter(workspace.permuted_q.data(), n));
      for (std::size_t limb = 0; limb < q; ++limb) {
        auto *c0 = result[i].data(0) + limb * n;
        add_poly_coeffmod(c0, workspace.permuted_q.data() + limb * n, n,
                          data->parms().q()[limb], c0);
      }
      result[i].scale() = encrypted.scale();
      result[i].correction_factor() = encrypted.correction_factor();
    }
  }
  destination = std::move(result);
}
void EvaluatorCkksBase::prepare_hoisted_rotations(
    const Ciphertext &input, CpuPreparedRotationSource &prepared,
    unsigned workers) const {
  const auto data = context_.crt_context()->get_context_data(input.parms_id());
  if (context_.using_hardware() ||
      (context_.key_switch_variant() != BV &&
       context_.key_switch_variant() != HYBRID) ||
      !data || !data->qp_rns_tool() || data->parms().scheme() != CKKS ||
      !input.is_valid() || !input.is_ntt_form() || input.size() != 2 ||
      input.poly_modulus_degree() != data->parms().degree() ||
      input.coeff_modulus_size() != data->parms().q().size() || workers < 1 ||
      workers > 64)
    throw std::invalid_argument(
        "invalid CPU CKKS prepared-hoist source or worker count");
  // Invalidate metadata before doing any fallible preparation work.
  prepared.key_parms_id_ = parms_id_zero;
  prepared.source_ = input;
  std::vector<std::uint64_t> coefficients;
  hoist_decompose_modup_ntt(context_, prepared.source_, prepared.decomposition_,
                            coefficients, MemoryManager::GetPool(), workers);
  prepared.key_parms_id_ = context_.crt_context()->key_parms_id();
  ++prepared.preparation_count_;
}
void EvaluatorCkksBase::rotate_many_prepared(
    const CpuPreparedRotationSource &prepared, const std::vector<int> &steps,
    const GaloisKeys &keys, CpuHoistWorkspace &workspace,
    std::vector<Ciphertext> &destination) const {
  const auto &source = prepared.source_;
  const auto &hoisted = prepared.decomposition_;
  const auto data = context_.crt_context()->get_context_data(source.parms_id());
  if (context_.using_hardware() ||
      prepared.key_parms_id_ != context_.crt_context()->key_parms_id() ||
      !data || !data->qp_rns_tool() || !source.is_valid() ||
      hoisted.parms_id != source.parms_id() ||
      hoisted.degree != source.poly_modulus_degree() ||
      hoisted.q_count != source.coeff_modulus_size() ||
      hoisted.p_count != data->qp_rns_tool()->base_p()->size() ||
      hoisted.digits_q_ntt.size() !=
          hoisted.dnum * hoisted.q_count * hoisted.degree ||
      hoisted.digits_p_ntt.size() !=
          hoisted.dnum * hoisted.p_count * hoisted.degree)
    throw std::invalid_argument("prepared rotation source/context mismatch");
  workspace.last_counts = {};
  const auto n = hoisted.degree, q = hoisted.q_count, p = hoisted.p_count;
  const auto key_q =
      context_.crt_context()->key_context_data()->parms().q().size();
  auto galois = context_.crt_context()->galois_tool();
  std::vector<std::uint32_t> elements(steps.size());
  for (std::size_t i = 0; i < steps.size(); ++i) {
    if (!steps[i])
      continue;
    const auto slots = static_cast<std::int64_t>(n / 2);
    if (static_cast<std::int64_t>(steps[i]) <= -slots ||
        static_cast<std::int64_t>(steps[i]) >= slots ||
        keys.parms_id() != context_.crt_context()->key_parms_id())
      throw std::invalid_argument("prepared rotation step/key mismatch");
    auto elt = galois->get_elt_from_step(steps[i]);
    if (keys.has_key(elt)) {
      validate_direct_key(keys, elt, n, q, p, hoisted.dnum);
      elements[i] = elt;
    }
  }
  std::vector<Ciphertext> results(steps.size());
  for (std::size_t i = 0; i < steps.size(); ++i) {
    if (!steps[i])
      results[i] = source;
    else if (!elements[i]) {
      rotate(source, results[i], steps[i], keys);
      ++workspace.last_counts.fallback_rotation_count;
    } else {
      keyswitch_multsum_no_moddown(context_, keys, elements[i], hoisted,
                                   workspace);
      moddown_qp_ciphertext_to_q(context_, hoisted, workspace, results[i],
                                 MemoryManager::GetPool());
      galois->apply_galois_ntt(ConstRNSIter(source.data(0), n), q, elements[i],
                               RNSIter(workspace.permuted_q.data(), n));
      for (std::size_t limb = 0; limb < q; ++limb)
        add_poly_coeffmod(results[i].data(0) + limb * n,
                          workspace.permuted_q.data() + limb * n, n,
                          data->parms().q()[limb],
                          results[i].data(0) + limb * n);
      results[i].scale() = source.scale();
      results[i].correction_factor() = source.correction_factor();
    }
  }
  destination = std::move(results);
}
} // namespace poseidon
