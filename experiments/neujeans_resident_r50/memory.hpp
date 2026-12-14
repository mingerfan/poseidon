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
namespace njr {
extern bool online,priming;
extern unsigned n,nq,np;
extern std::string stage,period;
extern thread_local std::string phase;
extern thread_local int pack;
struct Context {void restore()const{}};
struct Adapter {template<class... T> Adapter(const T&...){}};
inline const void* origin(const void* p){return p;}
struct Scope {template<class... T> Scope(const T&...){}};
struct Read {
    unsigned qreads=0,preads=0;
    template<class... T> Read(const T&...){}
    void digit(unsigned) {}
    void finish(){}
};
void init(unsigned,unsigned,unsigned);
void section(std::string);
void start();
void stop();
void encode_guard();
template<class... T> inline void dump(const T&...){}
template<class... T> inline void matrix(const T&...){}
template<class... T> inline void plain(const T&...){}
template<class... T> inline void plain_used(const T&...){}
template<class... T> inline void bank(const T&...){}
template<class... T> inline void simple(const T&...){}
template<class... T> inline void add_key(const T&...){}
}
