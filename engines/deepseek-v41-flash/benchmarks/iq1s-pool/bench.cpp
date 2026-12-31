#include "ds4_iq.cuh"
#include <hip/hip_runtime.h>
#include <vector>
#include <random>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
using namespace maya::ds4::gguf::iq;
#define H(x) do {auto status=(x);if(status!=hipSuccess){fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(status));exit(2);}}while(0)
template<class T> T *upload(const std::vector<T> &v){
 T* p=nullptr; size_t n=v.size()*sizeof(T); H(hipMalloc((void**)&p,n)); H(hipMemcpy(p,v.data(),n,hipMemcpyHostToDevice)); return p;
}
int main(int argc,char **argv){
 if(argc!=3)return 1;
 int device=atoi(argv[1]); H(hipSetDevice(device));
 constexpr int D=5120,F=2304,G=6,sets=12,bytes=D*F/256*50;
 std::mt19937 rng(37);
 std::vector<unsigned char> data(3*bytes*G*sets);
 for(size_t i=0;i<data.size();i+=50){
    data[i]=rng()&255;data[i+1]=0x14;
    for(int j=2;j<50;j++)data[i+j]=rng()&255;
 }
 auto blob=upload(data);
 std::vector<unsigned long long> ptr;
 for(int i=0;i<G*sets;i++)ptr.push_back((uintptr_t)(blob+3*bytes*i));
 auto pp=upload(ptr);
 std::vector<int8_t> x(8*6*D);
 for(auto &v:x)v=int(rng()%255)-127;
 Args a{};
 a.xq=a.hq=upload(x); a.hd=a.xd=upload(std::vector<float>(x.size()/32,0.001f));
 a.n_embd=D; a.n_ff=F; a.td=a.tg=a.tu=kIQ1_S; a.tr[1]=bytes; a.tr[2]=bytes*2;
 a.n_groups=upload(std::vector<int>{G});
 hipEvent_t start,end; H(hipEventCreate(&start));H(hipEventCreate(&end));
 FILE *f=fopen(argv[2],"wb"); if(!f)return 2;
 for(int count:{1,2,3,4,5,6,0}) {
    std::vector<int> starts{0},ents;
    for(int i=0;i<G;i++){for(int t=0;t<(count?count:i+1);t++)ents.push_back(i+8*t);starts.push_back(ents.size());}
    a.grp_ent=upload(ents);a.grp_start=upload(starts);
    for(int dn:{0,1}) {
        int n=(dn?D:F)*8*6; std::vector<float> out(n); a.h=a.part=upload(out);
        auto launch=[&](int i){a.grp_ptr=pp+(i%sets)*G; if(!(dn?down:gate_up)(a,G,count?count:6,nullptr))exit(3);};
        for(int i=0;i<sets;i++) launch(i);
        H(hipDeviceSynchronize());
        std::vector<float> times;
        for(int rep=0;rep<9;rep++) {
            H(hipEventRecord(start,nullptr));
            for(int i=0;i<sets*4;i++)launch(i);
            H(hipEventRecord(end,nullptr));H(hipEventSynchronize(end));float ms;
            H(hipEventElapsedTime(&ms,start,end));times.push_back(ms*1000/(sets*4));
        }
        H(hipMemcpy(out.data(),a.part,n*sizeof(float),hipMemcpyDeviceToHost));
        for(auto v:out)if(!std::isfinite(v))return 4;
        for(int e:ents) if(out[e*(dn?D:F)]==0)return 5;
        if(fwrite(out.data(),sizeof(float),n,f)!=size_t(n))return 6;
        std::sort(times.begin(),times.end());printf("GPU%d entries=%d %s %.2f us\n",device,count,dn?"DN":"GU",times[4]);
    }
 }
 fclose(f);
}
