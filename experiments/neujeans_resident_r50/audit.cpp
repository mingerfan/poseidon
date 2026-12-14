#include "audit.hpp"
#include <unordered_map>
#include <map>
#include <algorithm>
#include <mutex>
#include <fstream>
#include <sstream>
#include <iostream>
#include <thread>
#include <unistd.h>
#include <chrono>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <cstdlib>
namespace njr {
bool online=false,priming=false;
unsigned n=0,nq=0,np=0;
thread_local std::string phase="op";
thread_local int pack=-1;
std::string stage="context",period="setup";
namespace {
using Clock=std::chrono::steady_clock;
auto begin=Clock::now();
U now(){return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-begin).count();}
std::mutex mu;
struct Key {std::string id,kind;int step,elt;unsigned digits;U bytes;};
struct Pt {std::string kind,name;int level,diag;U bytes,capacity,uses;};
struct Event {U us;std::string period,stage,phase;int pack;std::string op,id;unsigned q,p,digits,qreads,preads;U mask;};
struct Snap {std::string label;U us,rss,minflt,majflt;};
std::vector<Snap> states;
std::map<std::string,Key> keys;
std::unordered_map<const void*,std::string> ptrs;
std::vector<Pt> pts;
std::unordered_map<const void*,size_t> idx;
std::map<std::pair<std::string,std::string>,std::vector<U>> uses;
std::vector<Event> calls;
std::size_t encodes=0;
std::string path(std::string name){
    auto out=std::getenv("RESNET50_RESULT_DIR"); if(!out)throw std::runtime_error("output directory required");
    return std::string(out)+"/"+name+".tsv";
}
void snapshot(){
    rusage r{};getrusage(RUSAGE_SELF,&r);
    states.push_back({stage,now(),U(r.ru_maxrss),U(r.ru_minflt),U(r.ru_majflt)});
}
void barrier(const char* tag){
    std::cout<<tag<<" "<<getpid()<<std::endl;
    if(std::getenv("NJR_SYNC") && std::cin.get()!='\n')throw std::runtime_error("sampler handshake");
}
}
void init(unsigned degree,unsigned q,unsigned p){
    n=degree;nq=q;np=p;calls.reserve(130000);states.reserve(320);pts.reserve(380000);
    add_key(nullptr,"PK","public",-1,-1,1,16ULL*n*(q+p));
    add_key(nullptr,"SK","main_secret",-1,-1,1,8ULL*n*(q+p));
    add_key(nullptr,"SK_tmp","sparse_secret",-1,-1,1,8ULL*n*(q+p));
}
void progress(const char* name){std::cout<<"PROGRESS "<<getpid()<<" "<<name<<" "<<now()<<std::endl;}
void section(std::string name){
    stage=std::move(name);phase="op";pack=-1;snapshot();
    if(online){
        std::string label="nj_"+std::to_string(states.size());
        prctl(PR_SET_NAME,label.c_str(),0,0,0);
    }else progress(stage.c_str());
}
void start(){
    dump("_ready");barrier("READY");
    period="online";online=true;
    prctl(PR_SET_NAME,"NJR_BEGIN",0,0,0);
    section("online_start");
}
void stop(){
    section("online_end");prctl(PR_SET_NAME,"NJR_END",0,0,0);
    online=false;period="verification";barrier("DONE");
}
void add_key(const void* ptr,std::string id,std::string kind,int step,int elt,unsigned digits,U bytes){
    if(!keys.emplace(id,Key{id,kind,step,elt,digits,bytes}).second)throw std::logic_error("duplicate key");
    if(ptr&&!ptrs.emplace(ptr,id).second)throw std::logic_error("duplicate key pointer");
}
void encode_guard(){
    if(online)throw std::logic_error("online CKKS encoding forbidden");
    std::lock_guard<std::mutex> lock(mu);++encodes;
}
void add_plain(const void* ptr,const std::string& kind,const std::string& name,int level,int diag,U bytes,U capacity){
    if(online)throw std::logic_error("online materialization");
    if(!ptr||level<0||level>=int(nq)||bytes!=8ULL*n*(level+1)||capacity<bytes)
        throw std::logic_error("invalid plaintext shape "+name+" L"+std::to_string(level)+" bytes "+std::to_string(bytes));
    std::lock_guard<std::mutex> lock(mu);
    if(!idx.emplace(ptr,pts.size()).second)throw std::logic_error("duplicate plaintext "+name);
    pts.push_back({kind,name,level,diag,bytes,capacity,0});
}
void plain_used(const void* ptr){
    if(!online)return;
    std::lock_guard<std::mutex> lock(mu);
    auto it=idx.find(ptr);if(it==idx.end())throw std::logic_error("unregistered plaintext at "+stage+"/"+phase);
    auto& pt=pts[it->second]; ++pt.uses;
    auto &v=uses[{stage,pt.name}];if(v.empty())v.resize(2);
    ++v[0]; v[1]+=pt.bytes;
}
void Read::finish(){
    if(!n)return;
    auto& id=ptrs.at(ptr);auto& key=keys.at(id);
    if(!digits||digits>key.digits||qreads!=digits*2*q||preads!=digits*2*p||mask!=(1ULL<<digits)-1||
      8ULL*n*(qreads+preads)>key.bytes)throw std::logic_error("read mismatch "+id);
    std::lock_guard<std::mutex> lock(mu);
    calls.push_back({now(),period,stage,phase,pack,path,id,q,p,digits,qreads,preads,mask});
}
void simple(std::string id,std::string op,unsigned q,unsigned p,unsigned parts,unsigned repeat){
    if(!n)return;
    std::lock_guard<std::mutex> lock(mu);
    calls.push_back({now(),period,stage,phase,pack,op,id,q,p,1,parts*repeat*q,parts*repeat*p,1});
}
void dump(const std::string& suffix){
    if(!n)return;
    std::ofstream ks(path("keys"+suffix)),ms(path("plaintexts"+suffix)),es(path("calls"+suffix)),ss(path("stages"+suffix)),us(path("uses"+suffix)),cs(path("checks"+suffix));
    ks<<"key\tkind\tstep\telt\tdigits\tfull_B\n";
    for(auto& [id,k]:keys)ks<<id<<'\t'<<k.kind<<'\t'<<k.step<<'\t'<<k.elt<<'\t'<<k.digits<<'\t'<<k.bytes<<'\n';
    ms<<"kind\tname\tlevel\tdiag\tbytes\tcapacity_B\tuses\n";
    for(auto& v:pts)ms<<v.kind<<'\t'<<v.name<<'\t'<<v.level<<'\t'<<v.diag<<'\t'<<v.bytes<<'\t'<<v.capacity<<'\t'<<v.uses<<'\n';
    es<<"idx\tus\tperiod\tstage\tphase\tpack\top\tkey\tlevel\tQ\tP\tdigits\tmask\tQ_polys\tP_polys\tfull_B\tread_B\n";
    size_t i=0;
    for(auto& e:calls){
        es<<++i<<'\t'<<e.us<<'\t'<<e.period<<'\t'<<e.stage<<'\t'<<e.phase<<'\t'<<e.pack<<'\t'<<e.op<<'\t'<<e.id<<'\t'<<int(e.q)-1<<'\t'<<e.q<<'\t'<<e.p<<'\t'<<e.digits<<'\t'<<e.mask<<'\t'<<e.qreads<<'\t'<<e.preads<<'\t'<<keys.at(e.id).bytes<<'\t'<<8ULL*n*(e.qreads+e.preads)<<'\n';
    }
    ss<<"idx\tstage\tus\tmaxrss_KiB\tminflt\tmajflt\n";i=0;
    for(auto& s:states)ss<<++i<<'\t'<<s.label<<'\t'<<s.us<<'\t'<<s.rss<<'\t'<<s.minflt<<'\t'<<s.majflt<<'\n';
    us<<"stage\tname\tuses\tbytes\n";
    for(auto& [k,v]:uses)us<<k.first<<'\t'<<k.second<<'\t'<<v[0]<<'\t'<<v[1]<<'\n';
    cs<<"N\tQ\tP\tencodes\tpt_objects\tkeys\tcalls\n"<<n<<'\t'<<nq<<'\t'<<np<<'\t'<<encodes<<'\t'<<pts.size()<<'\t'<<keys.size()<<'\t'<<calls.size()<<'\n';
    for(auto f:{&ks,&ms,&es,&ss,&us,&cs}){f->flush();if(!*f)throw std::runtime_error("probe write");}
}
} // namespace njr
