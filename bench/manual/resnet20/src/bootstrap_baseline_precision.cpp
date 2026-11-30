// Restore the historical fixed-2^45 StC-first degree59/DA2 contract, using
// existing double-hoist/EvalMod APIs and a real nonzero random secret.
// This does NOT approve security or fold the native output to scale 2^40.
#define POSEIDON_BOOTSTRAP_PRECISION_LIBRARY
#include "bootstrap_precision.cpp"
#include "poseidon/gpu/gpu_bootstrap_profile.h"
#include "network_key_budget.h"
#include <rmm/mr/device/statistics_resource_adaptor.hpp>
#include <chrono>
#include <functional>

// Diagnostic-only continuation hooks. The standalone baseline supplies no
// hooks and retains its native output. Continuations receive ciphertexts,
// never an encryptor or secret key, and can run only after the baseline guard.
struct BaselineMetadata {
    const PoseidonContext &ctx;
    CKKSEncoder &encoder;
    const EvalModPoly &poly;
    parms_id_type c2s_id;
    double c2s_scale;
    const GpuBootstrapData::EvalModData &native_plan;
    // LCDNN's imaginary-removing bootstrap preserves the complete complex
    // bootstrap circuit, then projects its output to Re(x) without consuming
    // a Q level. It does not remove the imaginary EvalMod branch.
    bool output_real_projection;
};
using RotationKeyFactory=std::function<GpuGaloisKeysData(const std::vector<int> &)>;
using ApplicationInputEncryptor=std::function<CT(const std::vector<double> &)>;
// The GPU library's own S2C-first Boot (the Runtime adapter's profile), built
// under this session's secret. Returns public evaluation material only.
using ManualBootProfileFactory=
    std::function<GpuBootstrapProfile(const GpuResNet20ManualOptions &,int)>;

ParametersLiteral make_application_keyswitch_parameters(
    const ParametersLiteral &global_parameters,
    std::size_t q_count,
    std::size_t p_count) {
    if(q_count<2 || q_count>global_parameters.q().size() ||
        p_count<2 || p_count>q_count || p_count>global_parameters.p().size()+global_parameters.q().size()-q_count)
        throw std::invalid_argument(
            "application KeySwitch requires 2 <= P <= Q and enough local special primes");
    ParametersLiteral parameters=global_parameters;
    parameters.set_modulus(
        std::vector<Modulus>(global_parameters.q().begin(),
            global_parameters.q().begin()+static_cast<std::ptrdiff_t>(q_count)),
        poseidon::agent22::level_special_primes(global_parameters,q_count,p_count));
    return parameters;
}

SecretKey make_application_keyswitch_secret(
    const KeyGenerator &global_keygen,
    const ParametersLiteral &global_parameters,
    const PoseidonContext &level_context,
    std::size_t q_count,
    std::size_t p_count) {
    const std::size_t degree=global_parameters.degree();
    const std::size_t global_q_count=global_parameters.q().size();
    const std::size_t global_p_count=global_parameters.p().size();
    const auto &source=global_keygen.secret_key().data();
    if(source.coeff_count()!=degree*(global_q_count+global_p_count))
        throw std::logic_error("global secret-key storage does not match Q/P parameters");
    SecretKey result;
    result.data().resize(level_context,level_context.crt_context()->key_parms_id(),
        degree*(q_count+p_count));
    if (q_count > global_q_count || p_count > global_p_count + global_q_count - q_count)
        throw std::logic_error("application evaluation key exceeds the secret basis");
    const auto prefix = std::min(p_count, global_p_count);
    auto *dest = result.data().data();
    std::copy_n(source.data(), degree * q_count, dest);
    std::copy_n(source.data() + degree * global_q_count, degree * prefix, dest + degree * q_count);
    if (p_count > prefix)
        std::copy_n(source.data() + degree * q_count, degree * (p_count - prefix),
                    dest + degree * (q_count + prefix));
    result.parms_id() = level_context.crt_context()->key_parms_id();
    return result;
}

// Stateless application-side KeySwitch material. Each instance reuses the
// global Q/P prime prefixes and exact secret polynomial, but owns only the P
// prefix required by its actual Q level. It contains public GPU material only
// after construction; the compatible secret never leaves this factory call.
struct ApplicationKeySwitchRuntime {
    ApplicationKeySwitchRuntime(const ParametersLiteral &global_parameters,
        const KeyGenerator &global_keygen,std::size_t q,std::size_t p,
        const std::vector<std::size_t> &active_q_counts,
        const std::vector<int> &rotation_steps,int device_id,
        bool create_relinearization_key)
        :q_count(q),p_count(p),effective_dnum((q+p-1)/p),
        parameters(make_application_keyswitch_parameters(global_parameters,q,p)),
        context(parameters) {
        auto compatible_secret=make_application_keyswitch_secret(global_keygen,
            global_parameters,context,q,p);
        KeyGenerator level_keygen(context,compatible_secret);
        gpu_parameters=std::make_unique<GpuParameterData>(
            context,device_id,active_q_counts);
        if(gpu_parameters->level_count()!=active_q_counts.size())
            throw std::logic_error("sparse application parameter level count changed");
        gpu_evaluator=std::make_unique<GpuEvaluator>(*gpu_parameters);
        if(create_relinearization_key) {
            RelinKeys host;level_keygen.create_relin_keys(host);
            gpu_relin_keys=GpuUploader::upload_relin_keys(host,device_id);
        }
        if(!rotation_steps.empty()) {
            GaloisKeys host;level_keygen.create_galois_keys(rotation_steps,host);
            gpu_galois_keys=GpuUploader::upload_galois_keys(host,device_id);
        }
    }
    std::size_t q_count,p_count,effective_dnum;
    ParametersLiteral parameters;
    PoseidonContext context;
    std::unique_ptr<GpuParameterData> gpu_parameters;
    std::unique_ptr<GpuEvaluator> gpu_evaluator;
    GpuRelinKeysData gpu_relin_keys;
    GpuGaloisKeysData gpu_galois_keys;
    GpuDoubleHoistWorkspace rotate_many_workspace;
};
using ApplicationKeySwitchFactory=std::function<std::unique_ptr<ApplicationKeySwitchRuntime>(
    std::size_t,std::size_t,const std::vector<std::size_t> &,
    const std::vector<int> &,bool,int)>;

struct BaselineContinuation {
    const BaselineMetadata &metadata;
    GpuEvaluator &eval;
    GpuRelinKeysData &keys;
    Replay &replay;
    const CT &real, &imag, &native_output;
    const Values &input, &noisy_input, &bootstrap_polynomial;
    // Public evaluation keys only; does not expose an encryptor or secret.
    RotationKeyFactory rotation_keys,bootstrap_rotation_keys;
};
struct BaselineSession {
    const BaselineMetadata &metadata;
    GpuEvaluator &eval;
    GpuRelinKeysData &keys;
    Replay &replay;
    // This encryptor is deliberately limited to real, bounded application
    // input slots. It exists for the encrypted ResNet stem only; callers do
    // not receive the secret key and cannot re-encrypt intermediate values.
    ApplicationInputEncryptor encrypt_application_input;
    RotationKeyFactory rotation_keys,bootstrap_rotation_keys;
    ApplicationKeySwitchFactory application_keyswitch;
    ManualBootProfileFactory manual_boot_profile;
};

const std::vector<std::uint32_t> historical_q_bits = {
    32,32,32,32,32,32,32,32,32,32,32,32,28,28,31,31,32,
    32,30,31,32,31,32,32,31,31,31,32,32,31,32,32,32,30};

// Q50 double-hoist matrices/scratch need more room than the earlier classic
// BSGS diagnostic. Keep an explicit cap and check an additional 8 GiB margin.
// Do not change the shared ReLU/old failed-bootstrap diagnostic pool policy.
struct BaselinePool {
    rmm::mr::cuda_memory_resource upstream;
    rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource> pool;
    // POSEIDON_S2C_POOL_STATS=1 counts live and peak bytes. Off by default so
    // the measured allocation path stays the plain pool.
    std::unique_ptr<rmm::mr::statistics_resource_adaptor<
        rmm::mr::device_memory_resource>> statistics;
    rmm::mr::device_memory_resource *previous;
    explicit BaselinePool(std::size_t cap,std::size_t initial=1<<20)
        : pool(&upstream,initial,cap), previous(rmm::mr::get_current_device_resource()) {
        const char *raw=std::getenv("POSEIDON_S2C_POOL_STATS");
        if(raw && *raw && std::string(raw)!="0")
            statistics=std::make_unique<rmm::mr::statistics_resource_adaptor<
                rmm::mr::device_memory_resource>>(&pool);
        rmm::mr::set_current_device_resource(statistics
            ? static_cast<rmm::mr::device_memory_resource *>(statistics.get())
            : &pool);
    }
    void report(const char *label) const {
        if(!statistics)return;
        const auto bytes=statistics->get_bytes_counter();
        std::cout<<"POOL_STATS at="<<label
            <<" live_MiB="<<double(bytes.value)/(1ULL<<20)
            <<" peak_MiB="<<double(bytes.peak)/(1ULL<<20)<<'\n';
    }
    ~BaselinePool() {
        report("exit");
        rmm::mr::set_current_device_resource(previous);
    }
};

// MiB from an environment variable, or the fallback when unset or malformed.
std::size_t environment_mib(const char *name,std::size_t fallback) {
    const char *raw=std::getenv(name);
    if(!raw || !*raw)return fallback;
    char *end=nullptr;const auto value=std::strtoull(raw,&end,10);
    return end && *end=='\0' && value!=0 ? static_cast<std::size_t>(value) : fallback;
}

ParametersLiteral manual_parameters(const std::string &fixture) {
    std::ifstream input(fixture);
    std::string version;
    std::size_t nq = 0, np = 0;
    if (!(input >> version >> nq >> np) || version != "RELU_PRECISION_V2" ||
        nq != poseidon::agent22::q_primes.size() || np != poseidon::agent22::p_primes.size())
        throw std::runtime_error("manual ResNet-20 requires its Q43/P22 fixture");
    std::vector<Modulus> q, p;
    for (std::size_t index = 0; index < nq + np; ++index) {
        std::uint64_t prime = 0;
        const auto expected = index < nq ? poseidon::agent22::q_primes[index]
                                         : poseidon::agent22::p_primes[index - nq];
        if (!(input >> prime) || prime != expected)
            throw std::runtime_error("manual ResNet-20 fixture prime mismatch");
        (index < nq ? q : p).emplace_back(prime);
    }
    return ParametersLiteral(CKKS, 16, 15, 40, 32768, 1, Modulus(0), q, p, sec_level_type::none);
}

void configure_evalmod_baseline() {
    setenv("POSEIDON_BOOTSTRAP_EVALMOD_DYNAMIC_RESCALE","1",1);
    setenv("POSEIDON_EVALMOD_LOG_SPLIT","3",1);
    setenv("POSEIDON_EVALMOD_FLAT_BSGS_B8","0",1);
    setenv("POSEIDON_EVALMOD_VIRTUAL_DEGREE_BOUND","0",1);
    setenv("POSEIDON_EVALMOD_LEAD_LEAF_RESPLIT","0",1);
}

void print_rescale_trace(const std::string &name, const GpuDoubleHoistWorkspace &w) {
    int i=0;
    for (const auto &s:w.matrix_rescale_trace) {
        std::cout<<"TRACE "<<name<<" stage="<<++i<<" q_in="<<s.input_q_count<<" q_out="<<s.output_q_count
            <<" input_log_scale="<<std::log2(s.input_scale)<<" output_log_scale="<<std::log2(s.output_scale)<<'\n';
    }
}

#include "bootstrap_ciphertext_stage.h"

int run_bootstrap_baseline(int argc, char **argv,
    const std::function<void(const BaselineMetadata &)> &on_metadata={},
    const std::function<int(const BaselineContinuation &)> &continuation={},
    const std::vector<std::complex<double>> *application_input=nullptr,
    bool output_real_projection=false,
    const std::function<int(const BaselineSession &)> &session_continuation={}) {
    try {
        if (argc != 5) throw std::invalid_argument("missing manual ResNet-20 fixture");
        const std::string mode=argv[1], profile=argv[2], dataset=argv[3];
        const bool metadata=mode=="--metadata-only";
        const bool bounded_requested = mode == "--bounded-inference";
        const bool performance=bounded_requested || mode=="--unsafe-performance-only";
        const bool continuous=performance;
        if (!metadata && mode!="--unsafe-accuracy-only" && !performance)
            throw std::runtime_error("explicit accuracy-only or performance-only flag required");
        if (dataset!="historical" && dataset!="grid" && dataset!="grid-near-zero") throw std::runtime_error("unknown dataset");
        if (application_input) {
            if (application_input->size()!=32768) throw std::runtime_error("application input must contain 32768 slots");
            for (auto x:*application_input)
                if (!std::isfinite(x.real()) || x.imag()!=0 || std::abs(x)>1)
                    throw std::runtime_error("application input must be real, finite and within [-1,1]");
            std::cout<<"INPUT_OVERRIDE application_packed_slots=true encrypted_once=true\n";
        }
        if (output_real_projection && !application_input && !session_continuation)
            throw std::runtime_error("LCDNN real projection requires a real application input");
        auto parms=manual_parameters(argv[4]);
        const auto nq=parms.q().size(), np=parms.p().size();
        const bool bounded_network = performance && session_continuation &&
                                     nq == poseidon::agent22::q_primes.size();
        if (bounded_requested && !bounded_network)
            throw std::invalid_argument("--bounded-inference requires the Q43 ResNet-20 profile");
        if (bounded_network) {
            const auto same_prime = [](const auto &modulus, auto value) { return modulus.value() == value; };
            if (entry_q != 24 || np != poseidon::agent22::p_primes.size() ||
                !std::equal(parms.q().begin(), parms.q().end(), poseidon::agent22::q_primes.begin(), same_prime) ||
                !std::equal(parms.p().begin(), parms.p().end(), poseidon::agent22::p_primes.begin(), same_prime))
                throw std::invalid_argument("bounded ResNet-20 requires the pinned Q43 chain and P prime table");
        }
        std::cout << std::unitbuf << std::setprecision(16)
                  << "PARAMETERS profile=" << profile << " N=" << parms.degree()
                  << " Q=" << nq << " P_table=" << np
                  << " secret_hamming_weight=" << parms.hamming_weight()
                  << " metadata_only=" << metadata << '\n';
        std::cout<<"Q_PRIMES"; for (auto &q:parms.q()) std::cout<<' '<<q.value(); std::cout<<'\n';
        std::cout<<"P_PRIMES"; for (auto &p:parms.p()) std::cout<<' '<<p.value(); std::cout<<'\n';
        configure_evalmod_baseline();
        const bool compact_chain = nq < 49;
        auto env_double = [](const char *name, double fallback) {
            const char *raw = std::getenv(name);
            if (!raw || !*raw) return fallback;
            char *end = nullptr; const double v = std::strtod(raw, &end);
            if (!end || *end != '\0' || !std::isfinite(v))
                throw std::invalid_argument(std::string(name) + " must be a finite number");
            return v;
        };
        auto env_u32 = [](const char *name, std::uint32_t fallback) {
            const char *raw = std::getenv(name);
            if (!raw || !*raw) return fallback;
            char *end = nullptr; const auto v = std::strtoul(raw, &end, 10);
            if (!end || *end != '\0')
                throw std::invalid_argument(std::string(name) + " must be an unsigned integer");
            return static_cast<std::uint32_t>(v);
        };
        const double boot_log_scale = compact_chain ? env_double("POSEIDON_S2C_BOOT_LOG_SCALE", 45.0) : 45.0;
        const double c2s_log_scale = compact_chain ? env_double("POSEIDON_S2C_C2S_LOG_SCALE", boot_log_scale) : 45.0;
        const std::uint32_t boot_da = compact_chain ? env_u32("POSEIDON_S2C_BOOT_DOUBLE_ANGLE", 3) : 2;
        const std::uint32_t boot_k = compact_chain ? env_u32("POSEIDON_S2C_BOOT_K", 12) : 25;
        const std::uint32_t boot_deg = compact_chain ? env_u32("POSEIDON_S2C_BOOT_DEGREE", 22) : 59;
        const std::uint32_t boot_split = compact_chain ? env_u32("POSEIDON_S2C_BOOT_LOG_SPLIT", 2) : 3;
        const bool boot_full = compact_chain && (env_u32("POSEIDON_S2C_BOOT_FULL_COEFFICIENTS", 1) != 0);
        if (compact_chain) {
            setenv("POSEIDON_EVALMOD_LOG_SPLIT", std::to_string(boot_split).c_str(), 1);
        }
        PoseidonFactory::get_instance()->set_device_type(DEVICE_SOFTWARE);
        auto ctx=PoseidonFactory::get_instance()->create_poseidon_context(parms);
        CKKSEncoder encoder(ctx);
        const double working_scale=std::exp2(boot_log_scale);
        const double c2s_plaintext_scale=std::exp2(c2s_log_scale);
        EvalModPoly poly(ctx,CosDiscrete,working_scale,0,5,boot_da,boot_k,0,boot_deg);
        if (boot_full) poly.enable_full_cosine_coefficients();
        const double c2s_scaling=poly.q_div()/(poly.k()*poly.sc_fac()*poly.q_diff());
        // Exact historical q0_over_message_ratio() policy: round the target
        // to a power of two, then approximate it with an integer multiplier.
        const double preparation_target=std::exp2(std::round(std::log2(ctx.crt_context()->q0()/32)));
        const double periods=boot_k*ctx.crt_context()->q0()*c2s_scaling/working_scale;
        if (std::abs(periods-1)>1e-12) throw std::runtime_error("integer-period contract violated");
        std::cout<<"CONTRACT preparation_target_log_scale="<<std::log2(preparation_target)
            <<" boot_log_scale="<<boot_log_scale
            <<" c2s_log_scale="<<c2s_log_scale
            <<" periods_per_integer="<<periods<<'\n';
        std::size_t predicted_q=nq; double predicted_scale=working_scale;
        for (int stage=0;stage<3;++stage) {
            auto before=predicted_q; predicted_scale*=c2s_plaintext_scale;
            while (predicted_q>1 && predicted_scale/parms.q()[predicted_q-1].value()>=(working_scale+1)/2) {
                predicted_scale/=parms.q()[--predicted_q].value();
            }
            std::cout<<"PLAN C2S stage="<<stage+1<<" q_in="<<before<<" q_out="<<predicted_q<<" output_log_scale="<<std::log2(predicted_scale)<<'\n';
        }
        poly.set_level_start(predicted_q-1);
        const auto c2s_id=ctx.crt_context()->parms_id_map().at(predicted_q-1);
        GpuEvalModUploadOptions upload_options;
        upload_options.dynamic_rescale=true;
        upload_options.polynomial_log_split=boot_split;
        upload_options.flat_bsgs_b8=false;
        upload_options.virtual_degree_bound=false;
        upload_options.lead_leaf_resplit=false;
        auto plan=GpuUploader::upload_eval_mod_high_precision(poly,encoder,c2s_id,0,nullptr,parms_id_zero,1,nullptr,true,
            std::numeric_limits<std::uint32_t>::max(),NAN,NAN,true,predicted_scale,true,upload_options);
        std::cout<<"PLAN EvalMod q_in="<<predicted_q<<" q_out="<<plan.output_q_count<<" output_log_scale="<<std::log2(plan.output_scale)
            <<" effective_degree="<<plan.polynomial_degree<<'\n';
        if (!compact_chain && (predicted_q!=nq-4 || plan.output_q_count!=nq-19))
            throw std::runtime_error("baseline Q schedule differs from historical 4+15");
        if (compact_chain && plan.output_q_count<static_cast<std::size_t>(entry_q))
            throw std::runtime_error("compact-chain EvalMod output Q is below entry_q");
        const BaselineMetadata metadata_state{
            ctx,encoder,poly,c2s_id,predicted_scale,plan,output_real_projection};
        if (on_metadata) on_metadata(metadata_state);
        if (metadata) { std::cout<<"RESULT metadata=PASS keys_generated=false gpu_executed=false\n"; return 0; }

        gpu_check_cuda(cudaSetDevice(0),"cudaSetDevice");
        std::size_t free,total; gpu_check_cuda(cudaMemGetInfo(&free,&total),"cudaMemGetInfo");
        // The continuous pool is reserved whole at start-up: 30 GiB on the
        // 32 GB V100 it was validated on. POSEIDON_S2C_POOL_MIB and
        // POSEIDON_S2C_POOL_HEADROOM_MIB size it for a smaller card.
        const std::size_t default_pool_mib=
            (continuous?std::size_t(30):(nq==50?std::size_t(18):std::size_t(12)))<<10;
        const std::size_t pool_mib=continuous
            ? environment_mib("POSEIDON_S2C_POOL_MIB",default_pool_mib)
            : default_pool_mib;
        const std::size_t headroom_mib=continuous
            ? environment_mib("POSEIDON_S2C_POOL_HEADROOM_MIB",1024)
            : std::size_t(8)<<10;
        const std::size_t pool_bytes=pool_mib<<20;
        if (free<pool_bytes+(headroom_mib<<20)) throw std::runtime_error(continuous
            ? "continuous resident mode needs its pool plus free headroom "
              "(POSEIDON_S2C_POOL_MIB, POSEIDON_S2C_POOL_HEADROOM_MIB)"
            : "need pool cap plus 8 GiB free headroom");
        std::cout<<"MEMORY pool_cap_GiB="<<double(pool_mib)/1024
            <<" pool_initial_GiB="<<(continuous?double(pool_mib)/1024:0.0)
            <<" startup_free_GiB="<<double(free)/(1ULL<<30)<<'\n';
        BaselinePool pool(pool_bytes,continuous?pool_bytes:(1<<20));
        SecretKey secret;
        std::unique_ptr<PoseidonContext> input_key_context;
        PublicKey pub;
        GpuRelinKeysData keys;
        double max_public_key_bits = 0;
        if (bounded_network) {
            constexpr std::size_t top_dnum = 4;
            const std::size_t top_p = (nq + top_dnum - 1) / top_dnum;
            auto input_parms = make_application_keyswitch_parameters(parms, nq, top_p);
            max_public_key_bits = poseidon::agent22::checked_key_bits(input_parms, nq, top_p);
            input_key_context = std::make_unique<PoseidonContext>(input_parms);
            const auto &crt = *input_key_context->crt_context();
            if (crt.parms_id_map().at(entry_q) != ctx.crt_context()->parms_id_map().at(entry_q))
                throw std::logic_error("incompatible Q25 input encryption level");
            const auto initial_secret = nonzero_secret(*input_key_context, EvaluationSecretCopy{ctx, secret});
            KeyGenerator input_generator(*input_key_context, initial_secret);
            input_generator.create_public_key(pub);
            if (pub.parms_id() != crt.key_parms_id() || pub.data().size() != 2 ||
                pub.data().coeff_modulus_size() != nq + top_p ||
                pub.data().poly_modulus_degree() != parms.degree())
                throw std::logic_error("invalid generated input public key");
            std::cout << "KEY_BUDGET kind=input_public storage_q=" << nq << " P=" << top_p
                      << " context_dnum=" << top_dnum << " log2_pq=" << max_public_key_bits << '\n';
        } else {
            secret = nonzero_secret(ctx);
        }
        KeyGenerator generator(ctx,secret);
        if (!bounded_network) {
            generator.create_public_key(pub);
            RelinKeys relin;
            generator.create_relin_keys(relin);
            keys = GpuUploader::upload_relin_keys(relin, 0);
        }
        Encryptor encryptor(input_key_context ? *input_key_context : ctx, pub);
        Decryptor decryptor(ctx,secret);
        GpuParameterData parameters(ctx,0); GpuEvaluator eval(parameters);
        Replay replay(ctx,encoder,decryptor,parameters,keys,!performance);
        // Cache host public evaluation keys. The session continuation decides
        // whether GPU key uploads have stage-local or whole-graph lifetime.
        std::map<std::vector<int>,GaloisKeys> host_rotation_cache;
        auto upload_keys=[&](const std::vector<int> &steps,bool double_hoist) {
            if (bounded_network)
                throw std::logic_error("global rotation key generation is disabled for bounded ResNet-20");
            for(int step:steps)
                if(step<0 || step>=32768 || (!double_hoist && step==0))
                    throw std::runtime_error("invalid public rotation step");
            auto [it,inserted]=host_rotation_cache.try_emplace(steps);
            if(inserted) {
                std::vector<std::uint32_t> elements;
                for(int step:steps)elements.push_back(ctx.crt_context()->galois_tool()->get_elt_from_step(step));
                generator.create_galois_keys(elements,it->second);
            }
            std::cout<<"PUBLIC_KEYS count="<<steps.size()<<" host_cache_hit="<<(!inserted)
                <<" double_hoist="<<double_hoist<<'\n';
            return double_hoist?GpuUploader::upload_double_hoist_galois_keys(it->second,0)
                :GpuUploader::upload_galois_keys(it->second,0);
        };
        RotationKeyFactory direct=[&](const auto &steps){return upload_keys(steps,false);};
        RotationKeyFactory boot=[&](const auto &steps){return upload_keys(steps,true);};
        ApplicationKeySwitchFactory application_keyswitch=
            [&](std::size_t q_count,std::size_t p_count,
                const std::vector<std::size_t> &active_q_counts,
                const std::vector<int> &steps,bool create_relin,int device_id) {
                if (bounded_network)
                    poseidon::agent22::checked_key_bits(parms, q_count, p_count);
                auto runtime = std::make_unique<ApplicationKeySwitchRuntime>(parms,generator,
                    q_count,p_count,active_q_counts,steps,device_id,create_relin);
                if (bounded_network) {
                    const auto check = [&](const auto &key, const char *kind) {
                        if (key.meta.q_count != q_count || key.meta.p_count != p_count)
                            throw std::logic_error("application key storage differs from its generated base");
                        max_public_key_bits = std::max(max_public_key_bits,
                            poseidon::agent22::audit_gpu_key(key, parms, q_count, kind));
                    };
                    if (create_relin) check(runtime->gpu_relin_keys, "application_relin");
                    if (!steps.empty()) check(runtime->gpu_galois_keys, "application_rotation");
                }
                return runtime;
            };
        ApplicationInputEncryptor encrypt_application_input=[&](const std::vector<double> &slots) {
            if(slots.size()!=32768)throw std::runtime_error("application encryption requires 32768 real slots");
            for(double value:slots)
                if(!std::isfinite(value) || std::abs(value)>1)
                    throw std::runtime_error("application encryption requires finite slots within [-1,1]");
            // Encode directly at the input Q level shared by both contexts.
            const auto input_id=ctx.crt_context()->parms_id_map().at(entry_q);
            Plaintext plain;encoder.encode(slots,input_id,std::exp2(40),plain);
            Ciphertext encrypted;encryptor.encrypt(plain,encrypted);
            if(encrypted.coeff_modulus_size()!=static_cast<std::size_t>(entry_q+1))
                throw std::logic_error("application input encryption did not produce Q(entry_q+1)");
            return GpuUploader::upload_ciphertext(encrypted,0);
        };
        ManualBootProfileFactory manual_boot_profile=
            [&](const GpuResNet20ManualOptions &options,int device) {
                if (bounded_network && options.level_special_modulus !=
                    GpuResNet20ManualOptions::LevelSpecialModulus::Secure)
                    throw std::invalid_argument("bounded ResNet-20 requires per-level bootstrap keys");
                auto profile=GpuBootstrapProfileBuilder::build_resnet20_manual(
                    ctx,generator,device,options);
                if (bounded_network)
                    max_public_key_bits = std::max(max_public_key_bits,
                        poseidon::agent22::audit_bounded_keys(profile, parms));
                // A level-aware special modulus: the Boot's key-switch levels
                // use their own P. Adopt those parameter levels into the
                // evaluator's table before the profile is first used.
                if(device==0) {
                    for(auto &level:profile.level_parameters)parameters.adopt_level(std::move(level));
                    profile.level_parameters.clear();
                }
                return profile;
            };
        if(session_continuation) {
            const int result = session_continuation(BaselineSession{metadata_state,eval,keys,replay,
                encrypt_application_input,direct,boot,application_keyswitch,manual_boot_profile});
            if (bounded_network && result == 0)
                std::cout << "NETWORK_KEY_BUDGET max_log2_pq=" << max_public_key_bits
                          << " limit_exclusive=" << poseidon::agent22::pq_budget_bits
                          << " global_relin=absent global_rotation=absent status=PASS" << std::endl;
            return result;
        }

        std::vector<std::complex<double>> message(32768);
        for (std::size_t i=0;i<message.size();++i)
            message[i]=dataset=="historical"
                ? std::complex<double>(double(i%17+1)/32,double(i%11+1)/64)
                : std::complex<double>(-0.5+double(i)/(message.size()-1),0);
        if (dataset!="historical") {message[0]=0;message[1]=-0.5;message[2]=0.5;}
        if (dataset=="grid-near-zero")
            for (int i=3;i<67;++i) message[i]=(i%2?1:-1)*std::exp2(-1-(i-3)/2);
        if (application_input) message=*application_input;
        Values expected(message.begin(),message.end());
        Plaintext plain; encoder.encode(message,std::exp2(40),plain);
        Ciphertext source; encryptor.encrypt(plain,source);
        auto full_input=GpuUploader::upload_ciphertext(source,0); CT input;
        eval.drop_modulus(full_input,input,parameters.get_level_by_q_count(6).parms_id);
        replay.check("baseline_input_Q6",input,expected);
        const auto noisy_input=decoded_values(replay,input);
        full_input=CT{};
        return bootstrap_existing_ciphertext(metadata_state,eval,keys,replay,input,expected,direct,boot,continuation);
    } catch (const std::exception &e) { std::cerr<<"ERROR "<<e.what()<<std::endl; return 2; }
}
