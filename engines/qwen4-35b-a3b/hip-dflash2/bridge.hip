// Qwen4 BF16 DFlash2 adapter for Project Maya and WarpGrid, Linux RDNA 3.
// The target verifier owns sampling, commit and rollback.
#include "q4_draft.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "dflash2/rocm/engine.hpp"
#include "shortlist.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "packed.hpp"

namespace q4 {
namespace {
using bf = __hip_bfloat16;
using net = ink::DFlash2RocmEngine;
constexpr int D=2048, V=248320, Window=2048, Mask=248077;
constexpr int chunk=256;
void check(hipError_t e) {
    if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
void blas(hipblasStatus_t s) {
    if (s!=HIPBLAS_STATUS_SUCCESS) throw std::runtime_error("DFlash hipBLAS status "+std::to_string(int(s)));
}
struct device_guard {
    int before;
    explicit device_guard(int device) { check(hipGetDevice(&before)); check(hipSetDevice(device)); }
    ~device_guard() { (void)hipSetDevice(before); }
};
// Maya stores [time, tap, channel]. WarpGrid consumes [tap, time, channel].
// Use coalesced wave reads and writes, without materializing a float transpose.
__global__ void pack_taps(const float *x, bf *dst, int n) {
    int t=blockIdx.y, k=blockIdx.z, i=blockIdx.x*256+threadIdx.x;
    dst[(k*n+t)*D+i]=bf(x[(t*5+k)*D+i]);
}
__global__ void expand_anchor(const float *emb, bf *dst) {
    int i=blockIdx.x*256+threadIdx.x;
    dst[blockIdx.y*D+i]=bf(emb[(blockIdx.y!=0)*D+i]);
}
struct gpu_resources {
    hipblasHandle_t handle=nullptr;
    hipStream_t stream=nullptr;
    std::unique_ptr<net> model;
    int device=0;
    ~gpu_resources() {
        int old=0;
        (void)hipGetDevice(&old);
        (void)hipSetDevice(device);
        if (stream) (void)hipStreamSynchronize(stream);
        model.reset();
        if (handle) (void)hipblasDestroy(handle);
        if (stream) (void)hipStreamDestroy(stream);
        (void)hipSetDevice(old);
    }
};
class hip_df final : public drafter {
    const model_tensors &w;
    gpu_resources gpu;
    shortlist::workspace top;
    packed::workspace q8;
    float *raw=nullptr, *embedding=nullptr;
    bf *taps=nullptr;
    std::vector<float> rows, anchor;
    int next=0, calls=0;
    double elapsed=0;
    void embed(int id) {
        auto t=w.tok_embd;
        if (id<0 || id>=V) throw std::runtime_error("invalid anchor");
        dequantize_row(t->type,t->data+id*row_bytes(t->type,D),anchor.data(),D);
    }
public:
    hip_df(const model &m,const std::string &dir): w(m.w()),anchor(D) {
        if (m.hp().n_embd!=D || m.hp().n_vocab!=V || !w.tok_embd || !w.output)
            throw std::runtime_error("requires Qwen4-35B-A3B target");
        const auto defaults=ink::DFlash2Config::qwen4_defaults();
        const auto c=ink::DFlash2Config::load_from_dir(dir,defaults);
        if (c.tap_mode!=defaults.tap_mode || c.target_layer_ids!=defaults.target_layer_ids || c.num_layers!=5 || c.num_heads!=16 ||
            c.hidden_size!=D || c.vocab_size!=V || c.num_kv_heads!=2 || c.head_dim!=128 ||
            c.block_size!=8 || c.intermediate_size!=6144 || c.sliding_window!=Window ||
            c.mask_token_id!=Mask || c.selector_top_k!=16 || c.selector_rank!=256 ||
            c.conv_kernel_size!=2 || c.conv_group_size!=16 || c.has_full_attention_layer())
            throw std::runtime_error("unexpected Qwen4 DFlash2 checkpoint geometry");
        if (auto v=std::getenv("MAYA_DFLASH_DEVICE")) gpu.device=std::stoi(v);
        if (gpu.device<0 || gpu.device>1) throw std::runtime_error("bad drafter device");
        device_guard guard(gpu.device);
        check(hipStreamCreateWithFlags(&gpu.stream,hipStreamNonBlocking));
        blas(hipblasCreate(&gpu.handle));
        blas(hipblasSetStream(gpu.handle,gpu.stream));
        gpu.model=std::make_unique<net>();
        auto &e=*gpu.model;
        embedding=(float*)e.gpu_alloc(2*D*sizeof(float));
        raw=(float*)e.gpu_alloc(chunk*5*D*sizeof(float));
        taps=(bf*)e.gpu_alloc(chunk*5*D*sizeof(bf));
        embed(Mask);
        check(hipMemcpy(embedding+D,anchor.data(),D*sizeof(float),hipMemcpyHostToDevice));
        int hot=65536;
        if (auto v=std::getenv("MAYA_DFLASH_VOCAB")) hot=std::stoi(v);
        if (hot<256 || hot>V || hot%256) throw std::runtime_error("draft vocab must be 256-aligned");
        auto head=(bf*)e.gpu_alloc(size_t(hot)*D*sizeof(bf));
        std::vector<uint16_t> buf(256*D);
        auto h=w.output;
        for (int base=0;base<hot;base+=256) {
            for (int j=0;j<256;j++) {
                dequantize_row(h->type,h->data+size_t(base+j)*row_bytes(h->type,D),anchor.data(),D);
                for (int i=0;i<D;i++) buf[j*D+i]=fp32_to_bf16(anchor[i]);
            }
            check(hipMemcpy(head+size_t(base)*D,buf.data(),buf.size()*2,hipMemcpyHostToDevice));
        }
        ink::DFlash2RocmLoadOptions opts;
        opts.df2_dir=dir;
        opts.defaults=defaults;
        opts.expected_hidden_size=D;
        opts.target_vocab_size=V;
        opts.hipblas=gpu.handle;
        opts.stream=gpu.stream;
        opts.target_lm_bf16=head;
        opts.default_hot_vocab=hot;
        opts.max_ctx_chunk=opts.ctx_cap_limit=chunk;
        ink::DFlash2RocmTargetHooks hooks;
        hooks.load_weights=[](auto &st,const ink::DFlash2Config &) {
            auto expect=[&](const std::string &key,std::vector<int64_t> shape) {
                size_t bytes=sizeof(bf);
                for(auto dim:shape) bytes*=dim;
                const auto &t=st.info(key);
                if (t.dtype!="BF16" || t.shape!=shape || t.nbytes!=bytes)
                    throw std::runtime_error("invalid tensor: "+key);
            };
            expect("candidate_selector.hidden_projection.weight",{256,D});
            expect("candidate_selector.predecessor_codebook",{V,256});
            expect("candidate_selector.successor_codebook",{V,256});
            expect("fc.weight",{D,5*D});
            expect("hidden_norm.weight",{D});
            expect("norm.weight",{D});
            for(int i=0;i<5;i++) {
                std::string p="layers."+std::to_string(i)+".";
                for(auto conv:{"attention_conv","mlp_conv"}) {
                    expect(p+conv+".base_kernel",{2,2,D});
                    expect(p+conv+".kernel_projection.weight",{512,D});
                }
                expect(p+"input_layernorm.weight",{D});
                expect(p+"post_attention_layernorm.weight",{D});
                expect(p+"mlp.gate_proj.weight",{6144,D});
                expect(p+"mlp.up_proj.weight",{6144,D});
                expect(p+"mlp.down_proj.weight",{D,6144});
                expect(p+"self_attn.q_proj.weight",{D,D});
                expect(p+"self_attn.o_proj.weight",{D,D});
                expect(p+"self_attn.k_proj.weight",{256,D});
                expect(p+"self_attn.v_proj.weight",{256,D});
                expect(p+"self_attn.q_norm.weight",{128});
                expect(p+"self_attn.k_norm.weight",{128});
            }
        };
        hooks.embed_block=[this](const int32_t*,int32_t,bf *dst,int b,int,hipStream_t stream) {
            expand_anchor<<<dim3(D/256,b),256,0,stream>>>(embedding,dst);
        };
        bool tiled=!std::getenv("MAYA_DFLASH_SERIAL_TOPK");
        const bool fast=std::getenv("MAYA_DFLASH_Q8") && std::string(std::getenv("MAYA_DFLASH_Q8"))=="1";
        if (fast && !tiled) throw std::runtime_error("packed mode requires tiled top-k");
        if (fast) {
            hooks.sel_hproj=[this](const bf *x,bf *dst,int n,hipStream_t s) {
                q8.run(x,q8.sel,dst,n,256,D,s);
            };
            hooks.attn_conv_proj=[this](int l,const bf *x,bf *dst,int n,hipStream_t s) {
                q8.run(x,q8.conv_a[l],dst,n,512,D,s);
            };
            hooks.mlp_conv_proj=[this](int l,const bf *x,bf *dst,int n,hipStream_t s) {
                q8.run(x,q8.conv_m[l],dst,n,512,D,s);
            };
            hooks.fc_proj=[this](const bf *x,bf *dst,int n,hipStream_t s) {
                auto &e=*gpu.model;
                if(n>8) e.bf16_linear(x,e.df2_fc,dst,n,D,5*D);
                else q8.run(x,q8.fc,dst,n,D,5*D,s);
            };
            hooks.kv_proj=[this](int l,const bf *x,bf *k,bf *v,int n,hipStream_t s) {
                auto &e=*gpu.model;
                if(n>8) {
                    e.bf16_linear(x,e.layers[l].k_proj,k,n,256,D);
                    e.bf16_linear(x,e.layers[l].v_proj,v,n,256,D);
                } else {
                    q8.run(x,q8.key[l],k,n,256,D,s);
                    q8.run(nullptr,q8.value[l],v,n,256,D,s);
                }
            };
            hooks.qkv_proj=[this](int l,const bf *x,bf *q,bf *k,bf *v,int n,hipStream_t s) {
                q8.run(x,q8.query[l],q,n,D,D,s);
                q8.run(nullptr,q8.key[l],k,n,256,D,s);
                q8.run(nullptr,q8.value[l],v,n,256,D,s);
            };
            hooks.o_proj=[this](int l,const bf *x,bf *dst,int n,hipStream_t s) {
                q8.run(x,q8.output[l],dst,n,D,D,s);
            };
            hooks.mlp_forward=[this](int l,const bf *x,bf *dst,int n,hipStream_t s) {
                auto &e=*gpu.model;
                q8.run(x,q8.gate[l],e.d_mlp_g,n,6144,D,s);
                q8.run(nullptr,q8.up[l],e.d_mlp_u,n,6144,D,s);
                ink::dflash2_rocm::launch_swiglu_inplace(e.d_mlp_g,e.d_mlp_u,n*6144,s);
                q8.run(e.d_mlp_g,q8.down[l],dst,n,D,6144,s);
            };
        }
        if (tiled) {
            top.init(e,hot);
            auto logits=(float*)e.gpu_alloc(7*hot*sizeof(float));
            hooks.lm_head_and_topk=[this,head,hot,logits,fast](const bf *x,int n,float *v,int32_t *id,hipStream_t stream) {
                const float one=1,zero=0;
                if (fast) q8.run(x,q8.head,logits,n,hot,D,stream);
                else blas(hipblasGemmEx(gpu.handle,HIPBLAS_OP_T,HIPBLAS_OP_N,hot,n,D,&one,head,HIP_R_16BF,D,
                     x,HIP_R_16BF,D,&zero,logits,HIP_R_32F,hot,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));
                top.run(logits,n,hot,v,id,stream);
            };
        }
        e.load(opts,std::move(hooks));
        if (!e.cfg.has_dynamic_conv || !e.cfg.has_candidate_selector)
            throw std::runtime_error("missing DFlash2 conv or selector");
        if (fast) {
            q8.init(e,head,hot,gpu.stream);
            check(hipStreamSynchronize(gpu.stream));
            std::fprintf(stderr,"HIP DF2 packed Q8 projections\n");
        }
        std::fprintf(stderr,"HIP DF2 device=%d draft_vocab=%d graph=%d\n",gpu.device,hot,int(e.use_hip_graph));
    }
    ~hip_df() override {
        if (calls) std::fprintf(stderr,"HIP DF2 calls=%d mean_ms=%.4f\n",calls,elapsed/calls);
    }
    draft_source source() const override { return draft_source::trained; }
    const char *name() const override { return "dflash2-hip"; }
    bool reads_sequence() const override { return true; }
    void begin(const int32_t*,size_t) override {
        device_guard guard(gpu.device);
        next=0;
        gpu.model->reset_slot(0);
    }
    void propose(const draft_query &q, draft_proposal &out) override {
        out.clear();
        const int pos=int(q.be->seq_len(q.seq));
        if (pos<0 || size_t(pos+1)!=q.n_hist) throw std::runtime_error("DF2 position mismatch");
        int n=std::min({int(q.n_max),7,127-pos%128});
        if (n<1 || pos>1048576-8) return;
        auto start=std::chrono::steady_clock::now();
        device_guard guard(gpu.device);
        auto &e=*gpu.model;
        if (next>pos || pos-next>Window) next=std::max(0,pos-Window);
        if (!q.be->dflash_read(q.seq,next,rows) || rows.size()!=size_t(pos-next)*5*D)
            throw std::runtime_error("missing committed tap rows");
        for (int off=0;next<pos;) {
            const int count=std::min(pos-next,chunk);
            check(hipMemcpyAsync(raw,rows.data()+size_t(off)*5*D,size_t(count)*5*D*sizeof(float),
                                  hipMemcpyHostToDevice,gpu.stream));
            pack_taps<<<dim3(D/256,count,5),256,0,gpu.stream>>>(raw,taps,count);
            e.store_context_kv(taps,count,count,next);
            next+=count;
            off+=count;
        }
        const int token=q.hist[pos];
        embed(token);
        check(hipMemcpyAsync(embedding,anchor.data(),D*sizeof(float),hipMemcpyHostToDevice,gpu.stream));
        out.tokens.resize(n);
        if (e.draft_tokens(token,pos,n,out.tokens.data())!=n) throw std::runtime_error("DF2 failed");
        for (auto id: out.tokens) if (id<0 || id>=V) throw std::runtime_error("bad draft token");
        elapsed+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        ++calls;
    }
};
}
std::unique_ptr<drafter> hip_drafter(const model &m,const std::string &dir) {
    return std::make_unique<hip_df>(m,dir);
}
}
