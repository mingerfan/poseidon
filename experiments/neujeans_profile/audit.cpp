#include "audit.hpp"
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <unistd.h>
#include <stdexcept>
namespace nj {
thread_local Context ctx;
static const char* names[]={
#define NJ_NAME(x) #x,
 NJ_METRICS(NJ_NAME)
#undef NJ_NAME
};
static const char* phase_names[]={"operator","to_ephemeral","mod_raise","to_main","C2S.1","C2S.2","C2S.3","C2S.real","D31.carrier","square.1","square.2","square.3","D31.harmonic","real_output"};
constexpr int levels=22;
static std::atomic<U> bins[phases][levels][nm]{};
static std::atomic<std::int64_t> live{0}, peak{0};
static bool active=false;
static std::string label;
static std::FILE* file=nullptr;
void add(Metric m,U count){
 if(active)bins[ctx.phase][ctx.level+1][m].fetch_add(count,std::memory_order_relaxed);
}
void maxval(Metric m,U count){
 if(!active)return;
 auto &slot=bins[ctx.phase][ctx.level+1][m];
 U old=slot.load(std::memory_order_relaxed);
 while(old<count&&!slot.compare_exchange_weak(old,count,std::memory_order_relaxed)){}
}
void loan(std::int64_t delta){
 auto current=live.fetch_add(delta,std::memory_order_relaxed)+delta;
 if(active&&delta>0){
     add(pool_borrow_B,delta);
     auto old=peak.load(std::memory_order_relaxed);
     while(old<current&&!peak.compare_exchange_weak(old,current,std::memory_order_relaxed)){}
 }
}
static U rss(){
 auto *p=std::fopen("/proc/self/statm","r");unsigned long a=0,b=0;
 if(!p)return 0;
 int read=std::fscanf(p,"%lu %lu",&a,&b);std::fclose(p);
 return read==2?b*static_cast<U>(sysconf(_SC_PAGESIZE)):0;
}
void begin(const char* text){
 if(active)throw std::logic_error("overlapping diagnostic stage");
 if(!file){
   const char* path=std::getenv("NEUJEANS_COUNTS");
   if(!path)return;
   file=std::fopen(path,"w");
   if(!file)throw std::runtime_error("open counters");
   std::fputs("stage\tphase\tlevel\tmetric\tvalue\n",file);
 }
 label=text;ctx={};active=true;
 peak=live.load();add(pool_start_B,live.load());add(rss_start_B,rss());
}
void end(){
 if(!active)return;
 ctx={};add(pool_peak_B,peak.load());add(pool_end_B,live.load());add(rss_end_B,rss());active=false;
 for(int ph=0;ph<phases;ph++)for(int lv=0;lv<levels;lv++)for(int m=0;m<nm;m++){
  auto x=bins[ph][lv][m].exchange(0);
  if(x)std::fprintf(file,"%s\t%s\t%d\t%s\t%llu\n",label.c_str(),phase_names[ph],lv-1,names[m],(unsigned long long)x);
 }
 std::fflush(file);
}
}
