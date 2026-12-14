#pragma once
#include <cstdint>

// Diagnostic build only. Counters are incremented per kernel or loop trip count.
namespace nj {
using U = std::uint64_t;
#define NJ_METRICS(X) \
 X(rot_direct) X(rot_batch) X(conjugate) X(ct_mul) X(square) X(relin) X(ct_add) X(ct_sub) X(pt_add) \
 X(pt_mul) X(pt_mac_calls) X(pt_acc_add) X(scalar_mul) X(scalar_acc_add) X(rescale) X(drop) \
 X(bootstrap) X(raise) X(encap) X(ks_normal) X(ks_hoisted) X(digits_applied) X(hoist_prepare) X(digits_prepared) \
 X(key_read_B) X(key_stored_B) X(galois_key_B) X(relin_key_B) X(encap_key_B) X(return_key_B) \
 X(ntt) X(intt) X(butterfly) X(ntt_normalize) X(galois_limb) X(base_extend_digit) X(base_reduce_component) \
 X(base_matrix_calls) X(base_terms) X(base_single_residues) X(poly_mul_coeff) X(poly_add_coeff) X(poly_sub_coeff) \
 X(lazy_mul_coeff) X(lazy_acc_coeff) X(rns_mul_coeff) X(rns_add_coeff) X(other_mul_coeff) X(other_add_coeff) \
 X(fft_complex_butterfly) X(weight_complex_mac) X(bulk_copy_B) X(bulk_zero_B) X(crt_compose_words) X(raise_residues) X(rss_start_B) X(rss_end_B) X(kernel_read_B) X(kernel_write_B) X(encode_vec) X(encode_scalar) X(encoded_B) X(weight_matrix_B) X(bias_B) \
 X(pool_borrow_B) X(pool_start_B) X(pool_peak_B) X(pool_end_B) X(hoist_workspace_max_B) X(prepared_digits_max_B)
#define NJ_ENUM(x) x,
enum Metric {NJ_METRICS(NJ_ENUM) nm};
#undef NJ_ENUM
enum Phase {main_op, ephemeral, modraise, return_switch, c2s1, c2s2, c2s3, c2s_real,
            carrier, square1, square2, square3, harmonic, final_real, phases};
struct Context {int level=-1; Phase phase=main_op; bool square_requested=false;};
extern thread_local Context ctx;
struct Guard { Context old=ctx; ~Guard(){ctx=old;} };
void begin(const char* label);
void end();
void add(Metric m,U count=1);
void maxval(Metric m,U count);
void loan(std::int64_t delta);
inline void io(U read,U write){add(kernel_read_B,read);add(kernel_write_B,write);}
inline void ks(bool hoisted,U n,U q,U p,U d){
    add(hoisted?ks_hoisted:ks_normal);add(digits_applied,d);
    add(key_read_B,2*n*(q+p)*d*8);
}
}
