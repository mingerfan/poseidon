// Continuous real-secret bootstrap -> ReLU diagnostic. No production gate bypass.
#define POSEIDON_RELU_PRECISION_LIBRARY
#include "relu_precision.cpp"
#include "poseidon/advance/homomorphic_dft.h"
#include "poseidon/advance/homomorphic_mod.h"
#include <set>

using Values = std::vector<Complex>;
using Diagonals = std::map<int, std::vector<std::complex<double>>>;

// S2C leaves the ciphertext exactly at q0. Scale it to the ModRaise target by
// a rounded integer, without consuming a modulus. GpuEvaluator's
// bootstrap_prepare_modraise_input did exactly this for an input already at q0
// until it began to require one modulus above q0; GpuEvaluator::bootstrap
// still does it for its own S2C-first profile.
void prepare_modraise_at_q0(const GpuEvaluator &eval,const CT &source,CT &destination,
    parms_id_type q0_parms_id,double target) {
    if (source.meta.parms_id!=q0_parms_id)
        throw std::runtime_error("ModRaise preparation expects the S2C output at q0");
    const double multiplier=std::round(target/source.meta.scale);
    if (!std::isfinite(multiplier) || multiplier<1 || multiplier>std::ldexp(1.0,53))
        throw std::runtime_error("ModRaise preparation multiplier is outside [1, 2^53]");
    eval.multiply_scalar(source,static_cast<std::uint64_t>(multiplier),destination);
    destination.meta.scale=source.meta.scale*multiplier;
}

Values plain_dft(const Values &x, const Diagonals &matrix) {
    Values out(x.size());
    for (const auto &[rotation, diagonal] : matrix) {
        if (diagonal.size()!=x.size()) throw std::runtime_error("DFT oracle size mismatch");
        for (std::size_t i=0;i<x.size();++i)
            out[i] += Complex(diagonal[i])*x[(i+rotation)&(x.size()-1)];
    }
    return out;
}
double compare_values(const std::string &name, const Values &got, const Values &ref) {
    if (got.size()!=ref.size()) throw std::runtime_error("oracle size mismatch");
    long double worst=0, squares=0;
    for (std::size_t i=0;i<got.size();++i) {
        auto e=std::abs(got[i]-ref[i]);
        if (!std::isfinite(e)) throw std::runtime_error("nonfinite oracle error");
        worst=std::max(worst,e); squares+=e*e;
    }
    std::cout<<"ORACLE "<<name<<" max_abs="<<worst<<" rms="<<std::sqrt(squares/got.size())<<'\n';
    return worst;
}
Values decoded_values(Replay &r, const CT &ct) {
    const auto d=r.decoded(ct); return Values(d.begin(),d.end());
}
Complex evalmod_plain(const EvalModPoly &poly, Complex x, long double fold_seed=1) {
    x += -0.5L/(poly.sc_fac()*(poly.sine_poly_b()-poly.sine_poly_a()));
    Complex prev=1, current=x;
    const auto &c=poly.sine_poly().data();
    Complex y=Complex(c.at(0))*fold_seed+Complex(c.at(1))*fold_seed*x;
    for (std::size_t d=2;d<c.size();++d) {
        auto next=2.0L*x*current-prev;
        y+=Complex(c[d])*fold_seed*next; prev=current; current=next;
    }
    long double constant=poly.sqrt_2pi()*fold_seed;
    for (unsigned i=0;i<poly.double_angle();++i) {
        constant*=constant; y=2.0L*y*y-constant;
    }
    return y;
}

CT trace_dft(const std::string &name, const CT &input,
    const GpuLinearMatrixGroup &matrix, const std::vector<Diagonals> &ideal,
    const GpuGaloisKeysData &keys, GpuEvaluator &eval, Replay &replay, Values ref) {
    CT current;
    for (std::size_t stage=0;stage<matrix.data().size();++stage) {
        const CT &source=stage?current:input;
        auto noisy=decoded_values(replay,source);
        auto local=plain_dft(noisy,ideal.at(stage));
        ref=plain_dft(ref,ideal.at(stage));
        CT product, next;
        eval.multiply_by_diag_matrix_bsgs(source,matrix.data()[stage],keys,0,product);
        eval.rescale_dynamic(product,next,matrix.rescale_min_scale());
        if (next.meta.q_count+matrix.rescale_counts().at(stage)!=source.meta.q_count)
            throw std::runtime_error("DFT Q schedule mismatch");
        const auto tag=name+"_stage"+std::to_string(stage+1);
        replay.check(tag+"_cumulative",next,ref);
        replay.check(tag+"_local_arithmetic",next,local);
        current=std::move(next);
    }
    return current;
}
