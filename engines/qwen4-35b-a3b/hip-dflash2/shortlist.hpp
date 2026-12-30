// Each wave emits the best 16 of 256. A discarded item already has 16
// better items in its own tile. Merging these lists therefore retains the
// global top 16, including ties resolved by original token ID.
#pragma once
namespace shortlist {
template<bool First>
__global__ void reduce(const float *__restrict__ x,const int *__restrict__ ix,
                       float *__restrict__ y,int *__restrict__ iy,int cols) {
    const int lane=threadIdx.x, row=blockIdx.y;
    float v[8];
    int id[8];
    #pragma unroll
    for(int j=0;j<8;j++) {
        int col=blockIdx.x*256+j*32+lane;
        int i=row*cols+col;
        v[j]=col<cols ? x[i] : -INFINITY;
        id[j]=col<cols ? (First ? col : ix[i]) : INT_MAX;
    }
    #pragma unroll 1
    for(int rank=0;rank<16;rank++) {
        float a=v[0];
        #pragma unroll
        for(int j=1;j<8;j++) a=fmaxf(a,v[j]);
        #pragma unroll
        for(int step=16;step;step/=2) a=fmaxf(a,__shfl_xor(a,step,32));
        int b=INT_MAX;
        #pragma unroll
        for(int j=0;j<8;j++) if(v[j]==a) b=min(b,id[j]);
        #pragma unroll
        for(int step=16;step;step/=2) b=min(b,__shfl_xor(b,step,32));
        #pragma unroll
        for(int j=0;j<8;j++) if(id[j]==b) { id[j]=INT_MAX; v[j]=-INFINITY; }
        if(lane==0) {
            int o=(row*gridDim.x+blockIdx.x)*16+rank;
            y[o]=a;
            iy[o]=b;
        }
    }
}
struct workspace {
    float *scores[2];
    int *ids[2];
    void init(ink::DFlash2RocmEngine &e,int hot) {
        size_t count=7*16*((hot+255)/256);
        for(int i=0;i<2;i++) {
            scores[i]=(float*)e.gpu_alloc(count*sizeof(float));
            ids[i]=(int*)e.gpu_alloc(count*sizeof(int));
        }
    }
    void run(const float *input, int n, int cols, float *out,int *indices,hipStream_t stream) const {
        const int *ix=nullptr;
        for(int stage=0;;stage++) {
            int blocks=(cols+255)/256;
            float *y=blocks==1 ? out : scores[stage&1];
            int *iy=blocks==1 ? indices : ids[stage&1];
            if (!stage) reduce<true><<<dim3(blocks,n),32,0,stream>>>(input,ix,y,iy,cols);
            else reduce<false><<<dim3(blocks,n),32,0,stream>>>(input,ix,y,iy,cols);
            if(blocks==1) return;
            input=y;
            ix=iy;
            cols=blocks*16;
        }
    }
};
}
