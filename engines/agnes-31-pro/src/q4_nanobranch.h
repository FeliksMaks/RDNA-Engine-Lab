// Project Maya - qwen4moe NanoBranch 0-VRAM BP-DAG + TAGE + BTB drafter plugin.
// Toggle: MAYA_Q4_NB=1 (default off). Optional: MAYA_Q4_NB_DAG=<path>, MAYA_Q4_NB_SPEC=2..8,
// MAYA_Q4_NB_CONF=0.35, MAYA_Q4_NB_LOG=1.
#pragma once

#if defined(MAYA_Q4_HAS_NANOBRANCH)

#include "q4_draft.h"
#include "nanobranch.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace q4 {

inline int q4_nb_mode() {
    static const int m = [] {
        const char * e = std::getenv("MAYA_Q4_NB");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return m;
}

inline int q4_nb_spec() {
    static const int k = [] {
        const char * e = std::getenv("MAYA_Q4_NB_SPEC");
        return e != nullptr ? std::max(2, std::min(12, std::atoi(e))) : 4;
    }();
    return k;
}

inline float q4_nb_conf() {
    static const float c = [] {
        const char * e = std::getenv("MAYA_Q4_NB_CONF");
        return e != nullptr ? (float) std::atof(e) : 0.40f;
    }();
    return c;
}

inline bool q4_nb_log() {
    static const bool b = [] {
        const char * e = std::getenv("MAYA_Q4_NB_LOG");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return b;
}

inline const nb_bpdag_t * q4_nb_shared_dag() {
    static const nb_bpdag_t * dag = []() -> const nb_bpdag_t * {
        const char * p = std::getenv("MAYA_Q4_NB_DAG");
        if (p == nullptr || *p == '\0') {
            p = nullptr; // Set MAYA_Q4_NB_PACK=/path/to/nanobranch-qwen38-qwen4.nbdag
        }
        const nb_bpdag_t * d = nb_bpdag_open_mmap(p);
        if (d != nullptr) {
            int32_t info[6] = {};
            nb_bpdag_info(d, info);
            std::fprintf(stderr, "maya-qwen4moe: nanobranch BP-DAG loaded vocab=%d bits=%d nodes=%d edges=%d pipes=%d (0 MiB VRAM)\n",
                         info[0], info[1], info[2], info[3], info[4]);
        } else {
            std::fprintf(stderr, "maya-qwen4moe: WARN failed to open nanobranch DAG %s (online BTB+TAGE only)\n", p);
        }
        return d;
    }();
    return dag;
}

class nanobranch_drafter final : public drafter {
  public:
    nanobranch_drafter() = default;
    ~nanobranch_drafter() override {
        if (q4_nb_log() && calls_ > 0) {
            nb_stats_t st{};
            if (ctx_ != nullptr) {
                nb_ctx_get_stats(ctx_, &st);
            }
            std::fprintf(stderr,
                         "maya-qwen4moe: nanobranch stats: calls=%lld offered=%lld lookups=%llu hits=%llu\n",
                         calls_, offered_, (unsigned long long) st.bpdag_lookups, (unsigned long long) st.bpdag_hits);
        }
        if (ctx_ != nullptr) {
            nb_ctx_destroy(ctx_);
            ctx_ = nullptr;
        }
    }
    draft_source source() const override { return draft_source::trained; }
    const char * name() const override { return "nanobranch"; }
    bool         reads_sequence() const override { return false; }

    void begin(const int32_t * prompt, size_t n) override {
        if (ctx_ == nullptr) {
            ctx_ = nb_ctx_create(static_cast<int32_t>(std::min<size_t>(std::max<size_t>(n + 4096, 65536), 524288)));
            if (ctx_ != nullptr) {
                if (const nb_bpdag_t * dag = q4_nb_shared_dag()) {
                    nb_ctx_set_bpdag(ctx_, dag, -1);
                }
            }
        }
        if (ctx_ != nullptr) {
            nb_ctx_reset_lane(ctx_, 1);
            if (prompt != nullptr && n > 0) {
                nb_ctx_ingest_prompt(ctx_, prompt, static_cast<int32_t>(n), 1);
            }
            fed_ = n;
        }
    }

    void wrote(int32_t tok) override {
        if (ctx_ != nullptr) {
            nb_ctx_append_tokens(ctx_, &tok, 1, 1);
            ++fed_;
        }
    }

    void propose(const draft_query & q, draft_proposal & out) override {
        out.clear();
        if (ctx_ == nullptr || q.n_max <= 0) {
            return;
        }
        int32_t extra = -1;
        if (q.hist != nullptr && q.n_hist > fed_) {
            if (q.n_hist - fed_ == 1) {
                extra = q.hist[q.n_hist - 1];
            } else {
                nb_ctx_append_tokens(ctx_, q.hist + fed_, static_cast<int32_t>(q.n_hist - fed_ - 1), 1);
                fed_  = q.n_hist - 1;
                extra = q.hist[q.n_hist - 1];
            }
        }
        const int max_w = std::min(q.n_max, 8);
        int32_t   toks[8]  = {};
        float     confs[8] = {};
        int32_t   tiers[8] = {};
        const int got = nb_ctx_predict(ctx_, extra, max_w, toks, confs, tiers);
        ++calls_;
        const float min_c = q4_nb_conf();
        const float floor_out = std::max(q.p_min, 0.0f);
        for (int i = 0; i < got; ++i) {
            if (confs[i] < min_c) {
                break;
            }
            out.tokens.push_back(toks[i]);
            // Ensure q4_draft's cut() respects MAYA_Q4_NB_CONF even when server default spec_min_p=0.5.
            out.cum.push_back(std::max(confs[i], floor_out));
        }
        offered_ += (long long) out.tokens.size();
    }

  private:
    nb_ctx_t * ctx_     = nullptr;
    size_t     fed_     = 0;
    long long  calls_   = 0;
    long long  offered_ = 0;
};

}  // namespace q4

#endif
