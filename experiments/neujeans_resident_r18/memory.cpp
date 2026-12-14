#include "audit.hpp"
#include <iostream>
#include <unistd.h>
#include <sys/prctl.h>
namespace njr {
bool online=false,priming=false;
unsigned n,nq,np;
std::string stage,period;
thread_local std::string phase;
thread_local int pack=-1;
static unsigned marker=0;
void init(unsigned v,unsigned q,unsigned p){n=v;nq=q;np=p;}
void section(std::string s){
    stage=std::move(s);++marker;
    if(online)prctl(PR_SET_NAME,("nj_"+std::to_string(marker)).c_str(),0,0,0);
    else std::cout<<"PROGRESS "<<getpid()<<" "<<stage<<std::endl;
}
void encode_guard(){if(online)throw std::runtime_error("unexpected online encoding");}
void start(){
    std::cout<<"READY "<<getpid()<<std::endl;
    if(std::cin.get()!='\n')throw std::runtime_error("start handshake");
    online=true;section("online_start");
}
void stop(){
    section("online_end");online=false;
    std::cout<<"DONE "<<getpid()<<std::endl;
    if(std::cin.get()!='\n')throw std::runtime_error("stop handshake");
}
}
