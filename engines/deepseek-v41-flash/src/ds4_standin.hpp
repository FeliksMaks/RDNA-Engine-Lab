// src/ds4/ds4_standin.hpp - MIT LocalMaxxer rank-4 SVD stand-in evaluator for DeepSeek-V4.1-Flash (AVX-512/AVX2).
// Replaces cold NVMe-stalled (or light RAM-skipped) routed experts with their trained low-rank SVD stand-in
// (`standins.bin`: 46,144 B/expert * 40 * 384 = 708,771,840 B) in ~10 microseconds/token instead of stalling
// 20-27 ms/tok on NVMe or dropping expert weight to zero.
// Toggle: DS4_STANDIN_FILE=/path/to/standins.bin  (plus DS4_STANDIN_SCALE=1.0, DS4_STANDIN_RANK=4).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace maya::ds4 {

struct StandinTable {
    static constexpr size_t kLayers = 40;
    static constexpr size_t kExperts = 384;
    static constexpr size_t kDim = 5120;
    static constexpr size_t kRank = 4;
    static constexpr size_t kHead = 16; // 16 floats = 64 bytes
    static constexpr size_t kRecBytes = kHead * 4 + (2 * kRank + 1) * kDim; // 46,144 B
    static constexpr size_t kTotalBytes = kLayers * kExperts * kRecBytes;   // 708,771,840 B

    const uint8_t* data = nullptr;
    size_t mapped_len = 0;
    int fd = -1;
    int ranks = 4;
    float scale = 1.0f;

    bool loaded() const { return data != nullptr; }

    bool load_from_env() {
        const char* p = std::getenv("DS4_STANDIN_FILE");
        if (p == nullptr || p[0] == '\0') return false;
        if (const char* rk = std::getenv("DS4_STANDIN_RANK")) {
            ranks = std::clamp(std::atoi(rk), 1, (int) kRank);
        }
        if (const char* sc = std::getenv("DS4_STANDIN_SCALE")) {
            scale = (float) std::atof(sc);
        }
#if !defined(_WIN32)
        fd = ::open(p, O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "ds4: standins: cannot open %s\n", p);
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || (size_t) st.st_size != kTotalBytes) {
            std::fprintf(stderr, "ds4: standins: unexpected size %lld (expected %zu)\n",
                         (long long) st.st_size, kTotalBytes);
            ::close(fd);
            fd = -1;
            return false;
        }
        void* m = ::mmap(nullptr, kTotalBytes, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
        if (m == MAP_FAILED) {
            std::fprintf(stderr, "ds4: standins: mmap failed for %s\n", p);
            ::close(fd);
            fd = -1;
            return false;
        }
        data = (const uint8_t*) m;
        mapped_len = kTotalBytes;
        std::fprintf(stderr, "ds4: standins: loaded %s (%.1f MB, rank=%d, scale=%.2f)\n",
                     p, kTotalBytes / (1024.0 * 1024.0), ranks, scale);
        return true;
#else
        return false;
#endif
    }

    ~StandinTable() {
#if !defined(_WIN32)
        if (data != nullptr && mapped_len > 0) ::munmap((void*) data, mapped_len);
        if (fd >= 0) ::close(fd);
#endif
    }

#if defined(__x86_64__)
    __attribute__((target("avx2,fma")))
    static inline float dot_i8_f32_avx2(const int8_t* a, const float* x, size_t n) {
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (size_t i = 0; i < n; i += 32) {
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (a + i)))),
                                 _mm256_loadu_ps(x + i), s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (a + i + 8)))),
                                 _mm256_loadu_ps(x + i + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (a + i + 16)))),
                                 _mm256_loadu_ps(x + i + 16), s2);
            s3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (a + i + 24)))),
                                 _mm256_loadu_ps(x + i + 24), s3);
        }
        __m256 t = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        return _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
    }

    __attribute__((target("avx2,fma")))
    static inline void axpy_i8_f32_avx2(float c, const int8_t* a, float* y, size_t n) {
        const __m256 v = _mm256_set1_ps(c);
        for (size_t i = 0; i < n; i += 16) {
            __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (a + i))));
            __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (a + i + 8))));
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(v, q0, _mm256_loadu_ps(y + i)));
            _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(v, q1, _mm256_loadu_ps(y + i + 8)));
        }
    }
#endif

    // Accumulate w * standin(layer, expert, x) into y[0..kDim)
    void add_one(int layer, int expert, const float* x, float w, float* y) const {
        if (!data || layer < 0 || (size_t) layer >= kLayers || expert < 0 || (size_t) expert >= kExperts) return;
        const uint8_t* rec = data + ((size_t) layer * kExperts + (size_t) expert) * kRecBytes;
        const float* h = (const float*) rec;
        const int8_t* vec0 = (const int8_t*) (rec + kHead * 4);
        const float ws = w * scale;
#if defined(__x86_64__)
        axpy_i8_f32_avx2(ws * h[0], vec0, y, kDim);
        for (int r = 0; r < ranks; ++r) {
            const float sr = h[1 + r];
            if (sr == 0.0f) continue;
            const int8_t* vr = vec0 + (size_t) (1 + r) * kDim;
            const int8_t* ur = vec0 + (size_t) (1 + kRank + r) * kDim;
            const float c = dot_i8_f32_avx2(vr, x, kDim) * sr + h[1 + 2 * kRank + r];
            axpy_i8_f32_avx2(ws * c * h[1 + kRank + r], ur, y, kDim);
        }
#else
        for (size_t i = 0; i < kDim; ++i) y[i] += ws * h[0] * (float) vec0[i];
        for (int r = 0; r < ranks; ++r) {
            const float sr = h[1 + r];
            if (sr == 0.0f) continue;
            const int8_t* vr = vec0 + (size_t) (1 + r) * kDim;
            const int8_t* ur = vec0 + (size_t) (1 + kRank + r) * kDim;
            float acc = 0.0f;
            for (size_t i = 0; i < kDim; ++i) acc += (float) vr[i] * x[i];
            const float c = (acc * sr + h[1 + 2 * kRank + r]) * ws * h[1 + kRank + r];
            for (size_t i = 0; i < kDim; ++i) y[i] += c * (float) ur[i];
        }
#endif
    }
};

} // namespace maya::ds4
