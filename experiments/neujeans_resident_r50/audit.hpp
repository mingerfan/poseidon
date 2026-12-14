#pragma once
#include <cstdint>
#include <string>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>
#include <complex>
#include <array>
#include <type_traits>

// The probe never records cryptographic material or plaintext coefficients.
namespace njr {
using U=std::uint64_t;
extern bool online, priming;
extern unsigned n, nq, np;
extern thread_local std::string phase;
extern thread_local int pack;
extern std::string stage, period;
struct Context {
    std::string name=phase;
    int id=pack;
    void restore() const { phase=name; pack=id; }
};
struct Scope {
    Context prior;
    Scope(std::string value,int p=-2) {phase=std::move(value);if(p!=-2)pack=p;}
    ~Scope(){prior.restore();}
};
void init(unsigned degree,unsigned q,unsigned p);
void section(std::string name);
void start();
void stop();
void dump(const std::string& suffix);
void progress(const char* name);
void encode_guard();
void add_plain(const void*,const std::string&,const std::string&,int,int,U,U);
void plain_used(const void*);
void add_key(const void* ptr,std::string id,std::string kind,int step,int elt,unsigned digits,U bytes);
void simple(std::string id,std::string op,unsigned q,unsigned p,unsigned parts=1,unsigned repeat=1);
struct Read {
    const void* ptr;
    const char* path;
    unsigned q,p;
    unsigned digits=0,qreads=0,preads=0;
    U mask=0;
    Read(const void* data,const char* op,unsigned q0,unsigned p0):ptr(data),path(op),q(q0),p(p0){}
    void digit(unsigned i){if(i>=63||((mask>>i)&1))throw std::logic_error("digit index");mask|=1ULL<<i;++digits;}
    void finish();
};
// BV to_main copies the original BACK row into a local RelinKeys adapter.
// Attribute its arithmetic to the bank row and retain the copy as a separate event.
inline thread_local const void *borrowed=nullptr,*owner=nullptr;
inline const void *origin(const void *p) {return p==borrowed?owner:p;}
struct Adapter {
    template<class T> Adapter(const T& src,const T& dest) {
        if(!n)return;
        if(borrowed || src.empty() || src.size()!=dest.size() || np!=1) throw std::logic_error("BV adapter shape");
        borrowed=&dest;owner=&src;
        Read rd(owner,"adapter_copy",nq,np);
        for(size_t i=0;i<src.size();++i){
            const auto &a=src[i].data(),&b=dest[i].data();
            if(a.data()==b.data() || a.size()!=2 || b.size()!=2 || a.poly_modulus_degree()!=n ||
               b.poly_modulus_degree()!=n || a.coeff_modulus_size()!=nq+np ||
               b.coeff_modulus_size()!=nq+np) throw std::logic_error("BV adapter copy");
            rd.digit(i);
            for(size_t j=0;j<a.size();++j) {
                rd.qreads+=a[j].rns_num_q();rd.preads+=a[j].rns_num_p();
            }
        }
        rd.finish();
    }
    ~Adapter() {borrowed=owner=nullptr;}
};
template<class P> void plain(const P& value,const std::string& kind,const std::string& name,int level,int diag=-1){
    add_plain(value.data(),kind,name,level,diag,value.coeff_count()*8ULL,value.capacity()*8ULL);
}
template<class M> void matrix(const M& m,const std::string& kind,const std::string& name,int level){
    for(auto& [k,v] : m.plain_vec) plain(v,kind,name,level,k);
}
template<class B> void bank(const B& row,const std::string& id,const std::string& kind,int step=-1,int elt=-1){
    if(row.empty()) throw std::logic_error("empty key");
    U bytes=0;
    for(auto& k:row){
        const auto& v=k.data();
        if(v.size()!=2 || v.poly_modulus_degree()!=n || v[0].rns_num_q()!=nq || v[0].rns_num_p()!=np)throw std::logic_error("unexpected key shape");
        bytes+=8ULL*v.size()*n*(v[0].rns_num_q()+v[0].rns_num_p());
    }
    add_key(&row,id,kind,step,elt,row.size(),bytes);
}
}
