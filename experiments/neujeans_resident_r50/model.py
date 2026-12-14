"""Transform only copies of the ResNet50 Q20 full NeuJeans graph."""
from core import Patch

def instrument_model(root):
    tr=root/'Trident'
    def model(f):return Patch(tr/'resnet_neujeans_q19'/f)
    x=Patch(tr/'resnet50_l3/bootstrap.cpp')
    x.before('return PoseidonRuntime(std::move(context),', 'njr::simple("SK","copy_runtime",njr::nq,njr::np);\n    ')
    x.save()
    # Exercise both switch paths and pointer mappings on the small upstream fixture.
    x=model('test_pipeline.cpp')
    x.before('  auto runtime = make_runtime(n, argc == 2 ? std::stoul(argv[1]) : 1);',r'''  njr::init(1u<<n,20,argc==2?std::stoul(argv[1]):1);
  njr::section("fixture");
''')
    x.before('  const auto profile = FunctionalReluProfile::load(profile_file());',r'''  auto tool=runtime.context.crt_context()->galois_tool();
  njr::bank(runtime.relin_keys.data(0),"RLK","relin");
  for(int step:rotations){
    const auto elt=tool->get_elt_from_step(step);
    njr::bank(keys.key(elt),step?"ROT_"+std::to_string(step):"CONJ",step?"rotation":"conjugate",step,elt);
  }
''')
    x.before('  std::cout << "PASS "', r'''  if(std::getenv("RESNET50_RESULT_DIR"))njr::dump("_fixture");
''')
    x.save()
    x=Patch(tr/'resnet20/parallel_utils.h')
    x.sub('[&, w] { fn(w); }','[&, w, tag=njr::Context{}] { tag.restore(); fn(w); }')
    x.save()
    x=Patch(tr/'resnet20/parallel_dft.cpp')
    x.after('for (const auto &matrix : matrices.data()) {',r'''
    njr::Scope matrix_stage(njr::phase=="C2S" ? "C2S."+std::to_string(1+(&matrix-&matrices.data().front())) : njr::phase);''')
    x.save()
    x=Patch(tr/'resnet50_868/sparse_encapsulation.cpp')
    x.before('encrypt_zero_symmetric(sparse,','njr::Scope init_low("make_low",int(j));\n        ')
    x.before('multiply_poly_scalar_coeffmod(main.data().data()', 'njr::simple("SK","low_message",1,0);\n        ')
    x.before('return_key_ = generator.create_switch_key(sparse, main);','njr::Scope init_ret("make_return");\n    ')
    x.after('return_key_ = generator.create_switch_key(sparse, main);',r'''
    if(njr::n){
        njr::bank(return_key_.data(0),"BACK","return");
        njr::add_key(&low_keys_,"LOW","gadget",-1,-1,digits,16ULL*digits*n);
    }''')
    x.before('for (std::size_t j = 0; j < low_keys_.size(); ++j)','njr::Read rd(&low_keys_,"gadget",1,0);\n    ')
    x.before('ntt_negacyclic_harvey(digit.data()', 'rd.digit(j);\n        ')
    x.before('dyadic_product_coeffmod(digit.data()', '++rd.qreads;\n            ')
    x.before('if (std::any_of(carry.begin()', 'rd.finish();\n    ')
    x.save()
    x=model('engine.h')
    x.before('private:\n  struct Prefix',r'''
  void record_axes() const;
  void preload(const std::string&, Layout, Layout, Sampling, const Kernel&,double,double);
private:
  struct Precomputed {
    std::vector<poseidon::LinearMatrixGroup> tails;
    std::vector<poseidon::Plaintext> biases;
    const Kernel *owner;
    double phase,bound;
    unsigned a,b;
    Sampling mode;
  };
  std::map<std::string,Precomputed> weights_;
  Precomputed make_weights(const std::string&,Layout,Layout,Sampling,const Kernel&,double,double);
public:
''')
    x.before('  struct Prefix {','private:\n')
    x.save()
    x=model('engine.cpp')
    a=x.text.index('  const auto roots = butterfly_roots(b.slots);')
    b=x.text.index('  // Hoist each input',a)
    original=x.text[a:b]
    x.sub(original,r'''
  Precomputed test_only;
  const bool fixture=njr::stage=="fixture"&&!njr::online;
  if(fixture)test_only=make_weights("",a,b,mode,kernel,phase,bound);
  const auto& cached=fixture?test_only:weights_.at(njr::stage);
  const auto& tails=cached.tails;
  if(cached.owner!=&kernel||cached.a!=a.h||cached.b!=b.h||cached.mode!=mode||
      cached.phase!=phase||cached.bound!=bound||tails.size()!=nop*np)
    throw std::logic_error("preload metadata mismatch");
  const unsigned baby=baby_channels(b.capacity);
''')
    x.before('Tensor Engine::convolve(const PreparedTensor &input',r'''
void Engine::record_axes() const {
  for(auto& [k,m]:axes_){
    auto [h,count,mode,lane,x]=k;
    auto kind=x?"axis_X":"axis_Y";
    const auto name=std::string(kind)+".H"+std::to_string(h)+".C"+std::to_string(count)+"."+
      (mode==Sampling::direct?"direct":mode==Sampling::average_pool?"avg":"stride2")+".lane"+std::to_string(lane);
    njr::matrix(m->data().at(0),kind,name,x?2:3);
  }
}
void Engine::preload(const std::string& name,Layout a,Layout b,Sampling mode,
                    const Kernel& kernel,double phase,double bound){
  if(njr::online||weights_.count(name))throw std::logic_error("preload order");
  njr::section(name);
  weights_.emplace(name,make_weights(name,a,b,mode,kernel,phase,bound));
}
Engine::Precomputed Engine::make_weights(const std::string& name,Layout a,Layout b,
                    Sampling mode,const Kernel& kernel,double phase,double bound){
  if(njr::online)throw std::logic_error("online weight preparation");
  const unsigned lp=lanes(mode,kernel.width),np=lp*a.packs(kernel.in),nop=b.packs(kernel.out);
'''+original+r'''
  std::vector<Plaintext> bias(nop);
  for(unsigned op=0;op<nop;++op){
    bias[op]=q0_bias(b,b.count(kernel.out,op),op,kernel,gain,roots,worker(0).encoder);
    if(!name.empty()){
      auto head=name+"/out"+std::to_string(op);
      njr::plain(bias[op],"conv_bias",head+"/bias",0);
      for(unsigned ip=0;ip<np;++ip){
        const auto& g=tails[op*np+ip];
        if(g.data().empty())continue;
        njr::matrix(g.data()[0],"fused",head+"/in"+std::to_string(ip/lp)+"/lane"+std::to_string(ip%lp),1);
      }
    }
  }
  return {std::move(tails),std::move(bias),&kernel,phase,bound,a.h,b.h,mode};
}
''')
    x.span('      const auto bias = q0_bias','      eval.add_plain(result, bias, result);','      const auto& bias=cached.biases.at(op);\n')
    x.after('context.parameters_literal()->scale(), bias_);',r'''
  if(njr::n){
    for(unsigned p=0;p<compact_.size();++p) njr::matrix(compact_[p].data()[0],"compact","head.compact."+std::to_string(p),3);
    njr::matrix(classifier_.data()[0],"fc","head.fc",2);
    njr::plain(bias_,"fc_bias","head.bias",1);
  }''')
    x.before('worker(w).dft.evaluate(input.packs[p]', 'njr::Scope tag("vertical",j);\n          ')
    x.before('worker(w).dft.evaluate(verticals[', 'njr::Scope tag("horizontal",j);\n      ')
    x.before('state.evaluator->prepare_hoisted_rotations(', 'njr::Scope tag("channel_baby",ip);\n      ')
    x.before('if (sum.is_valid() && giant)', 'njr::Scope tag("channel_giant",op);\n      ')
    x.before('Ct x_sum = input.packs[p];','njr::Scope tag("average_X",p);\n    ')
    x.before('Ct y_sum = x_sum;', 'njr::phase="average_Y";\n    ')
    x.before('worker_.dft.evaluate(y_sum', 'njr::phase="compact";\n    ')
    x.before('worker_.dft.evaluate(features', 'njr::Scope tag("classifier",0);\n  ')
    x.save()
    x=model('functional_tail.h')
    x.before('  poseidon::Polynomial carrier_;','  std::map<const FunctionalReluSite*,poseidon::Polynomial> harmonics_;\n')
    x.save()
    x=model('functional_tail.cpp')
    x.after('                              params.log_slots());','\n    if(njr::n)njr::matrix(c2s_.data()[j],"c2s","C2S."+std::to_string(j+1),top-j);')
    x.sub('  Polynomial harmonic;','''  if(!njr::online){
  auto& harmonic=harmonics_[&site];''')
    x.before('  const unsigned outer =', '''  }
  const auto& harmonic=harmonics_.at(&site);
''')
    for key,phase in [('auto ephemeral =','to_ephemeral'),('raiser.mod_raise','mod_raise'),('raised = encapsulation_','to_main'),('worker.dft.evaluate(raised','C2S'),('Ct conjugate;','C2S.real'),('worker.dft.evaluate_polynomial(carrier_','D31.carrier'),('worker.dft.evaluate_polynomial(harmonic','D31.harmonic')]:
        x.before(key, ('njr::pack=i; ' if phase=='to_ephemeral' else '')+f'njr::phase="{phase}";\n      ')
    x.before('eval.multiply_relin_dynamic(value,','njr::phase="square."+std::to_string(j+1);\n        ')
    x.after('evaluate_polynomial(harmonic, value, value, scale_, relin);','\n      njr::phase="activation.real";')
    x.save()
    network(model('network.cpp'))
    specialize_bv(tree=tr/'resnet_neujeans_q19')

def specialize_bv(tree):
    """BV rejects literal zero ciphertexts. Keep its offline warmup encrypted."""
    import shutil
    dst=tree/'network_bv.cpp'
    if dst.exists():raise FileExistsError(dst)
    shutil.copy2(tree/'network.cpp',dst)
    x=Patch(dst)
    x.span('      ct.resize(runtime_.context,runtime_.context.crt_context()', '      Tensor one{Layout(log_n_,7)',r'''      runtime_.encryptor.encrypt_zero(runtime_.context.crt_context()->parms_id_map().at(0),ct);
      ct.scale()=runtime_.scale;
      if(!ct.is_ntt_form() || ct.is_transparent()) throw std::logic_error("invalid BV warm-up");
''')
    x.save()
    cm=Patch(tree/'CMakeLists.txt')
    cm.text+='\nset_property(TARGET resnet50_neujeans_q20_n32768 PROPERTY SOURCES network_bv.cpp)\n'
    cm.save()

def network(x):
    x.before('gen.create_relin_keys(runtime_.relin_keys);','njr::phase="make_relin";\n    ')
    x.before('resnet20_parallel_galois_keys(runtime_', 'njr::phase="make_galois";\n    ')
    x.after('engine_.workers(), runtime_.galois_keys);',r'''
    auto tool=runtime_.context.crt_context()->galois_tool();
    njr::bank(runtime_.relin_keys.data(0),"RLK","relin");
    for(auto step:steps){
      const auto elt=tool->get_elt_from_step(step);
      const auto& row=runtime_.galois_keys.key(elt);
      njr::bank(row,step?"ROT_"+std::to_string(step):"CONJ",step?"rotation":"conjugate",step,elt);
    }
    size_t banks=0;
    for(auto& r:runtime_.galois_keys.data())banks+=!r.empty();
    if(banks!=steps.size())throw std::logic_error("key inventory mismatch");''')
    x.before('  void evaluate(std::size_t image',r'''
  void preload() {
    engine_.record_axes();
    Layout layout(log_n_,112);
    const auto& cfg=profile_->at("stem.relu1");
    engine_.preload("stem.conv+S2C L3->L0",layout,layout,Sampling::stride2,stem_,cfg.fit->phase,cfg.bound);
    for(const auto& b:boxes_){
      const auto& c=profile_->at(b.name+".relu1");
      const auto& m=profile_->at(b.name+".relu2");
      const auto& z=profile_->at(b.name+".relu3");
      if(b.main.size()!=3||b.main[2].sampling!=Sampling::direct)throw std::logic_error("bottleneck shape");
      auto mid=b.main[0].sampling==Sampling::direct?layout:Layout(log_n_,layout.h/2);
      auto next=b.main[1].sampling==Sampling::direct?mid:Layout(log_n_,mid.h/2);
      if((b.shortcut.sampling==Sampling::direct?layout.h:layout.h/2)!=next.h)throw std::logic_error("skip shape");
      engine_.preload(b.name+".conv1_S2K L1->L0",layout,mid,b.main[0].sampling,*b.main[0].kernel,c.fit->phase,c.bound);
      engine_.preload(b.name+".shortcut L3->L0",layout,next,b.shortcut.sampling,*b.shortcut.kernel,z.fit->phase,z.bound);
      engine_.preload(b.name+".conv2+S2C L3->L0",mid,next,b.main[1].sampling,*b.main[1].kernel,m.fit->phase,m.bound);
      engine_.preload(b.name+".conv3+S2C L3->L0",next,next,b.main[2].sampling,*b.main[2].kernel,z.fit->phase,z.bound);
      layout=next;
    }
    // Prime the D31 constants using one synthetic L0 pack per activation site.
    // This is measured separately from the real forward pass.
    njr::period="priming"; njr::priming=true;
    auto warm=[&](const std::string& site){
      njr::section("prime."+site);
      Ct ct;
      ct.resize(runtime_.context,runtime_.context.crt_context()->parms_id_map().at(0),2);
      std::fill_n(ct.data(),2*njr::n,std::uint64_t{0});
      ct.is_ntt_form()=true;ct.scale()=runtime_.scale;
      Tensor one{Layout(log_n_,7),1,{std::move(ct)}};
      bootstrap_.evaluate(std::move(one),profile_->at(site),runtime_.relin_keys,runtime_.galois_keys);
    };
    warm("stem.relu1");
    for(auto& b:boxes_){warm(b.name+".relu1");warm(b.name+".relu2");warm(b.name+".relu3");}
    njr::priming=false;njr::period="input";
  }
  auto reference(const std::vector<double>& pixels) const {
    auto activate=[&](PlainTensor& data,const std::string& name){
      const auto& site=profile_->at(name);
      for(auto& v:data.values){
        if(!std::isfinite(v)||std::abs(v)>site.bound)throw std::runtime_error("plain bound "+name);
        v=site.fit->evaluate(v,site.bound);
      }
    };
    auto ref=reference_conv(plain_input_tensor_from_image_slots(pixels),stem_,Sampling::stride2);
    activate(ref,"stem.relu1");
    for(const auto& b:boxes_){
      auto branch=reference_conv(ref,*b.main[0].kernel,b.main[0].sampling);
      auto skip=b.projection||b.shortcut.sampling!=Sampling::direct?reference_conv(ref,*b.shortcut.kernel,b.shortcut.sampling):ref;
      activate(branch,b.name+".relu1");
      branch=reference_conv(std::move(branch),*b.main[1].kernel,b.main[1].sampling);
      activate(branch,b.name+".relu2");
      branch=reference_conv(std::move(branch),*b.main[2].kernel,b.main[2].sampling);
      ref=plain_add(branch,skip);
      activate(ref,b.name+".relu3");
    }
    return plain_fully_connected(plain_average_pool(ref,boundary),weights_.linear_weight,
           weights_.linear_bias,kImageNetClassCount,final_channels);
  }
''')
    x.sub('void evaluate(std::size_t image, std::ostream &log) {','''void evaluate(std::size_t image, std::ostream &report) {
    std::ostringstream log;
    njr::section("reference");''')
    x.after('const auto pixels = read_plain_image_values(image, boundary);','\n    const auto expected=reference(pixels);')
    x.before('log << "begin " << label', 'njr::section(label);\n      ')
    x.sub('Tensor input, PlainTensor &ref,','Tensor input,')
    x.span('      for (auto &x : ref.values)', '      ++sites;', '')
    x.before('log << "begin input_encode_encrypt"', 'njr::section("input_encode_encrypt");\n      ')
    x.before('encrypt.encrypt(plain, grids[', 'njr::pack=j;\n      ')
    x.before('return timed("stem.conv+S2C','njr::start();\n      ')
    x.span('    auto plain = reference_conv(', '    tensor = activate(', '')
    x.sub('tensor), plain, "stem.relu1"','tensor), "stem.relu1"')
    x.span('      auto branch =', '      const auto relu1', '')
    x.sub('main), branch, relu1','main), relu1')
    x.span('        branch =\n            reference_conv', '          next = timed(', '        if (last) {\n')
    x.sub('next), branch, label','next), label')
    x.sub('      plain = std::move(branch);','')
    x.span('    const auto expected = plain_fully_connected','    Plaintext message;', '''    njr::stop();
    njr::section("decrypt_logits");
''')
    x.before('    if (sites != site_count', '''    report<<log.str()<<std::flush;
    njr::dump("");
''')
    x.before('  auto runtime = make_runtime(log_n);',r'''  if(first!=last || log_n!=default_log_n) throw std::invalid_argument("one image per fresh run; use matching executable");
  njr::init(1u<<log_n,trident::resnet50_l3::q_bits().size()+(std::string(name).ends_with("20")?1:0),log_n==15?1:5);
  njr::section("context");
''')
    x.before('  auto weights = load_weights();','  njr::section("load_weights");\n')
    x.before('  Network network(runtime,','  njr::section("shared_matrices");\n')
    x.before('  network.build_keys(log);','  njr::section("build_keys");\n')
    x.after('  network.build_keys(log);','\n  network.preload();')
    x.save()
