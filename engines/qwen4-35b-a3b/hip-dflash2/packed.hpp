#pragma once
// Packed signed Q8 for draft projections only. Single-stream scratch.
// Each group covers 128 coefficients. Each wave multiplies 512 per step.
namespace packed {
using bf=__hip_bfloat16;
struct matrix {
    int4 *data;
    float *scales;
};
__global__ void quantize(const bf *x, matrix dst) {
    int i=blockIdx.x*128+threadIdx.x;
    float a[4],m=0;
    #pragma unroll
    for(int j=0;j<4;j++) {
        a[j]=float(x[i*4+j]);
        m=fmaxf(m,fabsf(a[j]));
    }
    #pragma unroll
    for(int d=16;d;d/=2) m=fmaxf(m,__shfl_xor(m,d,32));
    float mul=m>0?127.f/m:0.f;
    unsigned bits=0;
    #pragma unroll
    for(int j=0;j<4;j++)
        bits|=(unsigned(int(nearbyintf(a[j]*mul)))&255u)<<(8*j);
    reinterpret_cast<unsigned*>(dst.data)[i]=bits;
    if(!(i%32)) dst.scales[i/32]=m*(1.f/127);
}
__device__ inline int dot(int4 a,int4 b) {
    int v=__builtin_amdgcn_sudot4(true,a.x,true,b.x,0,false);
    v=__builtin_amdgcn_sudot4(true,a.y,true,b.y,v,false);
    v=__builtin_amdgcn_sudot4(true,a.z,true,b.z,v,false);
    return __builtin_amdgcn_sudot4(true,a.w,true,b.w,v,false);
}
template<int M, class T>
__global__ void project(matrix x,matrix w,T *y,int rows,int stride) {
    const int row=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    float acc[M]={};
    #pragma unroll 4
    for(int c=lane;c<stride;c+=32) {
        const int i=row*stride+c;
        int4 a=w.data[i];
        float s=w.scales[i/8];
        #pragma unroll
        for(int t=0;t<M;t++) {
            const int j=t*stride+c;
            acc[t]+=float(dot(a,x.data[j]))*(s*x.scales[j/8]);
        }
    }
    #pragma unroll
    for(int t=0;t<M;t++) {
        #pragma unroll
        for(int d=16;d;d/=2) acc[t]+=__shfl_down(acc[t],d,32);
        if(!lane) y[t*rows+row]=T(acc[t]);
    }
}
struct workspace {
    matrix scratch,head,gate[5],up[5],down[5],query[5],key[5],value[5],output[5],fc,conv_a[5],conv_m[5],sel;
    static matrix alloc(ink::DFlash2RocmEngine &e,int n) {
        return {(int4*)e.gpu_alloc(n),(float*)e.gpu_alloc(n/128*sizeof(float))};
    }
    void init(ink::DFlash2RocmEngine &e,const bf *lm,int hot,hipStream_t stream) {
        scratch=alloc(e,8*10240);
        auto pack=[&](const bf *w,int n) {
            auto a=alloc(e,n);
            quantize<<<n/512,128,0,stream>>>(w,a);
            return a;
        };
        sel=pack(e.df2_sel_hproj,256*2048);
        fc=pack(e.df2_fc,2048*10240);
        head=pack(lm,hot*2048);
        for(int i=0;i<5;i++) {
            auto &l=e.layers[i];
            conv_a[i]=pack(l.attn_conv_proj,512*2048);
            conv_m[i]=pack(l.mlp_conv_proj,512*2048);
            query[i]=pack(l.q_proj,2048*2048);
            key[i]=pack(l.k_proj,256*2048);
            value[i]=pack(l.v_proj,256*2048);
            output[i]=pack(l.o_proj,2048*2048);
            gate[i]=pack(l.gate_proj,6144*2048);
            up[i]=pack(l.up_proj,6144*2048);
            down[i]=pack(l.down_proj,2048*6144);
        }
    }
    template<class T>
    void run(const bf *x,matrix w,T *y,int m,int n,int k,hipStream_t s) {
        // nullptr reuses the previous quantization for the second MLP branch.
        if(x) quantize<<<m*k/512,128,0,s>>>(x,scratch);
        switch(m) {
#define BATCH(B) case B: project<B><<<n/4,128,0,s>>>(scratch,w,y,n,k/16); break
            BATCH(1); BATCH(2); BATCH(3); BATCH(4);
            BATCH(5); BATCH(6); BATCH(7); BATCH(8);
#undef BATCH
            default: throw std::runtime_error("invalid draft width");
        }
    }
};
}
