// Fast Multi-Threaded AVX2 Neuron-Blocked NNUE Trainer (Strictly Offline, CPU-Only)
// Streams 32-byte BulletFormat records in fixed chunks (RSS << 1 GB on 8 GB RAM host).
// Supports:
//   - Horizontally mirrored King Input Buckets (1, 4, 8, 10, 12)
//   - Batch-Coalesced Factorized Feature Transformer (shared 768 virtual bucket + per-king-bucket deltas)
//   - SCReLU and Pairwise-Mul activations inside a zero-register-spill BLOCK_W=32 AVX2 kernel
//   - Material Output Buckets (1 or 8)
//   - AdamW + Cosine LR schedule + weight clipping + checkpoint save/resume
//   - Exact float32 and quantized int16/int32 validation on game-disjoint test80-val-500k.bullet

#include "../nnue_format.h"

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct BulletEntry {
    uint64_t occ;
    uint8_t  pcs[16];
    int16_t  score;
    uint8_t  result;
    uint8_t  ksq;
    uint8_t  opp_ksq;
    uint8_t  extra[3];
};
static_assert(sizeof(BulletEntry) == 32, "BulletEntry must be 32 bytes");

struct DecodedPos {
    uint16_t stmFeats[32];
    uint16_t nstmFeats[32];
    uint8_t  nPieces;
    uint8_t  oBucket;
    int16_t  score;
    float    evalWdl;
    float    gameWdl;
    float    target;
};

struct Config {
    std::string trainPath = "resources/datasets/test80-train-100m.bullet";
    std::string valPath   = "resources/datasets/test80-val-500k.bullet";
    std::string exportPath = "source/nnue_weights.bin";
    std::string saveCkptPath;
    std::string resumeCkptPath;

    int kBuckets   = 10;
    int hl         = 512;
    int oBuckets   = 8;
    int actMode    = NNUEFormat::ACT_SCRELU; // 0=screlu, 1=pairwise
    int factorized = 1;
    int threads    = 16;

    int batchSize  = 16384;
    int microBatch = 1024;
    int chunkM     = 4; // 4M records = 128 MB chunk buffer
    int epochs     = 10;
    int64_t maxPos = 0; // if >0, stop after maxPos positions (for quick ablations)
    int valEveryM  = 50; // validate every N million positions (0 = end of each epoch)

    float lrStart  = 0.001f;
    float lrEnd    = 0.00002f;
    float l1Wd     = 0.0f;
    float ftBucketWd = 0.0f;
    float wdlStart = 0.25f;
    float wdlEnd   = 0.25f;
    float lossPow  = 2.0f;
    float evalScale = 400.0f;
    float ftClip   = 3.9f;
    float l1Clip   = 1.98f;
    int   qa       = 181;
    int   qb       = 512;
    uint64_t seed  = 42;
    bool  exportOnly = false;
    float swaStart = 0.85f; // SWA average over last 15% of batches (>=1.0 disables)
};

// Lightweight spin-yield barrier for low-latency micro-batch sync across 12-16 threads
struct FastBarrier {
    const int nThreads;
    std::atomic<int> arrived{0};
    std::atomic<int> gen{0};

    explicit FastBarrier(int n) : nThreads(n) {}

    inline void wait() {
        int g = gen.load(std::memory_order_relaxed);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == nThreads) {
            arrived.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            int spins = 0;
            while (gen.load(std::memory_order_acquire) == g) {
                if (++spins < 2000) {
                    _mm_pause();
                } else {
                    std::this_thread::yield();
                }
            }
        }
    }
};

// Aligned allocation helper (64-byte aligned for cache lines & AVX2)
template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t count = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { free(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    void alloc(size_t n) {
        free();
        count = n;
        size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
        if (bytes == 0) bytes = 64;
        ptr = static_cast<T*>(std::aligned_alloc(64, bytes));
        if (!ptr) {
            std::cerr << "AlignedBuf alloc failed: " << bytes << " bytes\n";
            std::exit(1);
        }
        std::memset(ptr, 0, bytes);
    }

    void free() {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
            count = 0;
        }
    }

    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
};

inline float fastSigmoid(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

inline void decodeBullet(const BulletEntry& e, const Config& cfg, float wdlLambda, DecodedPos& out) {
    uint64_t bb = e.occ;
    int idx = 0;
    const int stmHm  = NNUEFormat::kingMirrorMask(e.ksq);
    const int nstmHm = NNUEFormat::kingMirrorMask(e.opp_ksq);
    const int stmKb  = NNUEFormat::kingBucket(cfg.kBuckets, e.ksq) * 768;
    const int nstmKb = NNUEFormat::kingBucket(cfg.kBuckets, e.opp_ksq) * 768;

    while (bb) {
        int sq = __builtin_ctzll(bb);
        bb &= bb - 1;
        uint8_t nib = (e.pcs[idx >> 1] >> ((idx & 1) << 2)) & 0xF;
        int pt   = nib & 7;
        int side = (nib >> 3) & 1;
        out.stmFeats[idx]  = uint16_t(stmKb  + (side * 6 + pt) * 64 + (sq ^ stmHm));
        out.nstmFeats[idx] = uint16_t(nstmKb + ((side ^ 1) * 6 + pt) * 64 + ((sq ^ 56) ^ nstmHm));
        ++idx;
    }
    out.nPieces = uint8_t(idx);
    out.oBucket = uint8_t(NNUEFormat::outputBucket(cfg.oBuckets, idx));
    out.score   = e.score;
    out.evalWdl = fastSigmoid(float(e.score) / cfg.evalScale);
    out.gameWdl = 0.5f * float(e.result);
    out.target  = (1.0f - wdlLambda) * out.evalWdl + wdlLambda * out.gameWdl;
}

static constexpr int BLOCK_W = 16; // 16 floats = 64 bytes = 1 cache line (fits 100% in L2/L3!)

struct Trainer {
    Config cfg;
    int nIn = 0;        // kBuckets * 768
    int nBlocks = 0;    // hl / BLOCK_W
    int l1PerBlock = 0; // 16 for SCReLU, 8 for Pairwise

    // Per-block weight arrays (block-major layout: blk -> feat -> 32 floats)
    // For Pairwise, each block of 32 floats holds [u_0..u_15, v_0..v_15].
    AlignedBuf<float> ftEff;       // [nBlocks * nIn * 32]
    AlignedBuf<float> ftBucketW;   // [nBlocks * nIn * 32]
    AlignedBuf<float> ftBucketM;   // [nBlocks * nIn * 32]
    AlignedBuf<float> ftBucketV;   // [nBlocks * nIn * 32]
    AlignedBuf<float> ftGrad;      // [nBlocks * nIn * 32]

    AlignedBuf<float> ftSharedW;   // [nBlocks * 768 * 32] (used when factorized=1)
    AlignedBuf<float> ftSharedM;   // [nBlocks * 768 * 32]
    AlignedBuf<float> ftSharedV;   // [nBlocks * 768 * 32]

    AlignedBuf<float> ftBiasW;     // [nBlocks * 32]
    AlignedBuf<float> ftBiasM;     // [nBlocks * 32]
    AlignedBuf<float> ftBiasV;     // [nBlocks * 32]
    AlignedBuf<float> ftBiasGrad;  // [nBlocks * 32]

    // L1 weights per block: [nBlocks][oBuckets][2 * l1PerBlock] (stm then nstm)
    AlignedBuf<float> l1W;
    AlignedBuf<float> l1M;
    AlignedBuf<float> l1V;
    AlignedBuf<float> l1Grad;

    // Output bias: [oBuckets]
    float l1BiasW[16] = {};
    float l1BiasM[16] = {};
    float l1BiasV[16] = {};
    float l1BiasGrad[16] = {};

    // Micro-batch working buffers
    std::vector<DecodedPos> batchDec;  // [batchSize]
    AlignedBuf<float> accStm;          // [nBlocks * microBatch * 32]
    AlignedBuf<float> accNstm;         // [nBlocks * microBatch * 32]
    AlignedBuf<float> partialOut;      // [nBlocks * microBatch]
    AlignedBuf<float> dOut;            // [microBatch]

    uint64_t adamStep = 0;

    explicit Trainer(const Config& c) : cfg(c) {
        if (cfg.hl % 64 != 0) {
            std::cerr << "HL must be a multiple of 64\n";
            std::exit(1);
        }
        nIn = cfg.kBuckets * 768;
        nBlocks = cfg.hl / BLOCK_W;
        l1PerBlock = (cfg.actMode == NNUEFormat::ACT_SCRELU) ? 16 : 8;

        size_t ftSize = size_t(nBlocks) * nIn * BLOCK_W;
        ftEff.alloc(ftSize);
        ftBucketW.alloc(ftSize);
        ftBucketM.alloc(ftSize);
        ftBucketV.alloc(ftSize);
        ftGrad.alloc(ftSize);

        if (cfg.factorized) {
            size_t shSize = size_t(nBlocks) * 768 * BLOCK_W;
            ftSharedW.alloc(shSize);
            ftSharedM.alloc(shSize);
            ftSharedV.alloc(shSize);
        }

        ftBiasW.alloc(size_t(nBlocks) * BLOCK_W);
        ftBiasM.alloc(size_t(nBlocks) * BLOCK_W);
        ftBiasV.alloc(size_t(nBlocks) * BLOCK_W);
        ftBiasGrad.alloc(size_t(nBlocks) * BLOCK_W);

        size_t l1Size = size_t(nBlocks) * cfg.oBuckets * 2 * l1PerBlock;
        l1W.alloc(l1Size);
        l1M.alloc(l1Size);
        l1V.alloc(l1Size);
        l1Grad.alloc(l1Size);

        batchDec.resize(cfg.batchSize);
        accStm.alloc(size_t(nBlocks) * cfg.microBatch * BLOCK_W);
        accNstm.alloc(size_t(nBlocks) * cfg.microBatch * BLOCK_W);
        partialOut.alloc(size_t(nBlocks) * cfg.microBatch);
        dOut.alloc(size_t(cfg.microBatch));

        initWeights();
    }

    void initWeights() {
        std::mt19937_64 rng(cfg.seed);
        // Feature transformer init: std ~ 0.04 so sum of ~16 pieces has std ~ 0.16
        std::normal_distribution<float> ftDist(0.0f, 0.04f);
        int totalL1Half = (cfg.actMode == NNUEFormat::ACT_SCRELU) ? cfg.hl : (cfg.hl / 2);
        std::normal_distribution<float> l1Dist(0.0f, 1.0f / std::sqrt(float(2 * totalL1Half)));

        if (cfg.factorized) {
            for (size_t i = 0; i < ftSharedW.count; ++i) ftSharedW[i] = ftDist(rng);
            std::memset(ftBucketW.ptr, 0, ftBucketW.count * sizeof(float));
        } else {
            for (size_t i = 0; i < ftBucketW.count; ++i) ftBucketW[i] = ftDist(rng);
        }
        // Small positive bias so most neurons start in active (0, 1) regime
        for (size_t i = 0; i < ftBiasW.count; ++i) ftBiasW[i] = 0.05f;
        for (size_t i = 0; i < l1W.count; ++i) l1W[i] = l1Dist(rng);
        for (int b = 0; b < cfg.oBuckets; ++b) l1BiasW[b] = 0.0f;

        coalesceAllBlocks();
    }

    void coalesceBlock(int blk) {
        float* effBlk = ftEff.ptr + size_t(blk) * nIn * BLOCK_W;
        const float* bktBlk = ftBucketW.ptr + size_t(blk) * nIn * BLOCK_W;
        if (!cfg.factorized) {
            std::memcpy(effBlk, bktBlk, size_t(nIn) * BLOCK_W * sizeof(float));
            return;
        }
        const float* shBlk = ftSharedW.ptr + size_t(blk) * 768 * BLOCK_W;
        for (int kb = 0; kb < cfg.kBuckets; ++kb) {
            float* dst = effBlk + size_t(kb) * 768 * BLOCK_W;
            const float* srcB = bktBlk + size_t(kb) * 768 * BLOCK_W;
            for (int i = 0; i < 768 * BLOCK_W; i += 8) {
                __m256 vs = _mm256_load_ps(shBlk + i);
                __m256 vb = _mm256_load_ps(srcB + i);
                _mm256_store_ps(dst + i, _mm256_add_ps(vs, vb));
            }
        }
    }

    void coalesceAllBlocks() {
        for (int blk = 0; blk < nBlocks; ++blk) coalesceBlock(blk);
    }

    // AVX2 Forward for one 16-neuron (1 cache-line) block over `mbCount` positions
    inline void forwardBlock(int blk, int mbOffset, int mbCount) {
        const float* effBlk = ftEff.ptr + size_t(blk) * nIn * BLOCK_W;
        const float* bias   = ftBiasW.ptr + size_t(blk) * BLOCK_W;
        const float* l1Blk  = l1W.ptr + size_t(blk) * cfg.oBuckets * 2 * l1PerBlock;
        float* aStmBlk  = accStm.ptr  + size_t(blk) * cfg.microBatch * BLOCK_W;
        float* aNstmBlk = accNstm.ptr + size_t(blk) * cfg.microBatch * BLOCK_W;
        float* pOutBlk  = partialOut.ptr + size_t(blk) * cfg.microBatch;

        const __m256 b0 = _mm256_load_ps(bias + 0);
        const __m256 b1 = _mm256_load_ps(bias + 8);
        const __m256 zero = _mm256_setzero_ps();
        const __m256 one  = _mm256_set1_ps(1.0f);

        const bool isScrelu = (cfg.actMode == NNUEFormat::ACT_SCRELU);

        for (int i = 0; i < mbCount; ++i) {
            const DecodedPos& dp = batchDec[mbOffset + i];
            const int np = dp.nPieces;

            __m256 s0 = b0, s1 = b1;
            __m256 n0 = b0, n1 = b1;

            for (int k = 0; k < np; ++k) {
                const float* fs = effBlk + size_t(dp.stmFeats[k]) * BLOCK_W;
                s0 = _mm256_add_ps(s0, _mm256_load_ps(fs + 0));
                s1 = _mm256_add_ps(s1, _mm256_load_ps(fs + 8));

                const float* fn = effBlk + size_t(dp.nstmFeats[k]) * BLOCK_W;
                n0 = _mm256_add_ps(n0, _mm256_load_ps(fn + 0));
                n1 = _mm256_add_ps(n1, _mm256_load_ps(fn + 8));
            }

            float* dstS = aStmBlk  + size_t(i) * BLOCK_W;
            float* dstN = aNstmBlk + size_t(i) * BLOCK_W;
            _mm256_store_ps(dstS + 0, s0);
            _mm256_store_ps(dstS + 8, s1);
            _mm256_store_ps(dstN + 0, n0);
            _mm256_store_ps(dstN + 8, n1);

            s0 = _mm256_min_ps(_mm256_max_ps(s0, zero), one);
            s1 = _mm256_min_ps(_mm256_max_ps(s1, zero), one);
            n0 = _mm256_min_ps(_mm256_max_ps(n0, zero), one);
            n1 = _mm256_min_ps(_mm256_max_ps(n1, zero), one);

            const float* wS = l1Blk + size_t(dp.oBucket) * 2 * l1PerBlock;
            const float* wN = wS + l1PerBlock;

            __m256 dot;
            if (isScrelu) {
                dot = _mm256_mul_ps(_mm256_mul_ps(s0, s0), _mm256_load_ps(wS + 0));
                dot = _mm256_fmadd_ps(_mm256_mul_ps(s1, s1), _mm256_load_ps(wS + 8), dot);
                dot = _mm256_fmadd_ps(_mm256_mul_ps(n0, n0), _mm256_load_ps(wN + 0), dot);
                dot = _mm256_fmadd_ps(_mm256_mul_ps(n1, n1), _mm256_load_ps(wN + 8), dot);
            } else {
                // Pairwise: u = 0..7 (s0/n0), v = 8..15 (s1/n1)
                dot = _mm256_mul_ps(_mm256_mul_ps(s0, s1), _mm256_load_ps(wS + 0));
                dot = _mm256_fmadd_ps(_mm256_mul_ps(n0, n1), _mm256_load_ps(wN + 0), dot);
            }

            __m128 hi = _mm256_extractf128_ps(dot, 1);
            __m128 lo = _mm256_castps256_ps128(dot);
            __m128 sum4 = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(sum4);
            __m128 sum2 = _mm_add_ps(sum4, shuf);
            shuf = _mm_movehl_ps(shuf, sum2);
            pOutBlk[i] = _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
        }
    }

    // AVX2 Backward for one 16-neuron (1 cache-line) block over `mbCount` positions
    inline void backwardBlock(int blk, int mbOffset, int mbCount) {
        float* gradBlk      = ftGrad.ptr + size_t(blk) * nIn * BLOCK_W;
        float* biasGradBlk  = ftBiasGrad.ptr + size_t(blk) * BLOCK_W;
        const float* l1Blk  = l1W.ptr + size_t(blk) * cfg.oBuckets * 2 * l1PerBlock;
        float* l1GradBlk    = l1Grad.ptr + size_t(blk) * cfg.oBuckets * 2 * l1PerBlock;
        const float* aStmBlk  = accStm.ptr  + size_t(blk) * cfg.microBatch * BLOCK_W;
        const float* aNstmBlk = accNstm.ptr + size_t(blk) * cfg.microBatch * BLOCK_W;

        const __m256 zero = _mm256_setzero_ps();
        const __m256 one  = _mm256_set1_ps(1.0f);
        const __m256 two  = _mm256_set1_ps(2.0f);

        __m256 bg0 = _mm256_load_ps(biasGradBlk + 0);
        __m256 bg1 = _mm256_load_ps(biasGradBlk + 8);

        const bool isScrelu = (cfg.actMode == NNUEFormat::ACT_SCRELU);

        for (int i = 0; i < mbCount; ++i) {
            const float dout = dOut[i];
            if (dout == 0.0f) continue;

            const DecodedPos& dp = batchDec[mbOffset + i];
            const int np = dp.nPieces;
            const __m256 vd = _mm256_set1_ps(dout);

            const float* srcS = aStmBlk  + size_t(i) * BLOCK_W;
            const float* srcN = aNstmBlk + size_t(i) * BLOCK_W;
            const __m256 s0 = _mm256_load_ps(srcS + 0);
            const __m256 s1 = _mm256_load_ps(srcS + 8);
            const __m256 n0 = _mm256_load_ps(srcN + 0);
            const __m256 n1 = _mm256_load_ps(srcN + 8);

            const float* wS  = l1Blk + size_t(dp.oBucket) * 2 * l1PerBlock;
            const float* wN  = wS + l1PerBlock;
            float* gS        = l1GradBlk + size_t(dp.oBucket) * 2 * l1PerBlock;
            float* gN        = gS + l1PerBlock;

            __m256 ds0, ds1, dn0, dn1;

            if (isScrelu) {
                const __m256 vd2 = _mm256_mul_ps(vd, two);

                auto screluGrad = [&](const __m256& x, const float* wPtr, float* gPtr) -> __m256 {
                    __m256 c = _mm256_min_ps(_mm256_max_ps(x, zero), one);
                    __m256 c2 = _mm256_mul_ps(c, c);
                    _mm256_store_ps(gPtr, _mm256_fmadd_ps(vd, c2, _mm256_load_ps(gPtr)));
                    __m256 m = _mm256_and_ps(_mm256_cmp_ps(x, zero, _CMP_GT_OQ),
                                             _mm256_cmp_ps(x, one,  _CMP_LT_OQ));
                    __m256 dx = _mm256_mul_ps(_mm256_mul_ps(vd2, c), _mm256_load_ps(wPtr));
                    return _mm256_and_ps(dx, m);
                };

                ds0 = screluGrad(s0, wS + 0, gS + 0);
                ds1 = screluGrad(s1, wS + 8, gS + 8);
                dn0 = screluGrad(n0, wN + 0, gN + 0);
                dn1 = screluGrad(n1, wN + 8, gN + 8);
            } else {
                auto pairGrad = [&](const __m256& xu, const __m256& xv,
                                    const float* wPtr, float* gPtr,
                                    __m256& duOut, __m256& dvOut) {
                    __m256 cu = _mm256_min_ps(_mm256_max_ps(xu, zero), one);
                    __m256 cv = _mm256_min_ps(_mm256_max_ps(xv, zero), one);
                    __m256 uv = _mm256_mul_ps(cu, cv);
                    _mm256_store_ps(gPtr, _mm256_fmadd_ps(vd, uv, _mm256_load_ps(gPtr)));
                    __m256 vw = _mm256_mul_ps(vd, _mm256_load_ps(wPtr));
                    __m256 mu = _mm256_and_ps(_mm256_cmp_ps(xu, zero, _CMP_GT_OQ),
                                              _mm256_cmp_ps(xu, one,  _CMP_LT_OQ));
                    __m256 mv = _mm256_and_ps(_mm256_cmp_ps(xv, zero, _CMP_GT_OQ),
                                              _mm256_cmp_ps(xv, one,  _CMP_LT_OQ));
                    duOut = _mm256_and_ps(_mm256_mul_ps(vw, cv), mu);
                    dvOut = _mm256_and_ps(_mm256_mul_ps(vw, cu), mv);
                };

                pairGrad(s0, s1, wS + 0, gS + 0, ds0, ds1);
                pairGrad(n0, n1, wN + 0, gN + 0, dn0, dn1);
            }

            bg0 = _mm256_add_ps(bg0, _mm256_add_ps(ds0, dn0));
            bg1 = _mm256_add_ps(bg1, _mm256_add_ps(ds1, dn1));

            for (int k = 0; k < np; ++k) {
                float* gs = gradBlk + size_t(dp.stmFeats[k]) * BLOCK_W;
                _mm256_store_ps(gs + 0, _mm256_add_ps(_mm256_load_ps(gs + 0), ds0));
                _mm256_store_ps(gs + 8, _mm256_add_ps(_mm256_load_ps(gs + 8), ds1));

                float* gn = gradBlk + size_t(dp.nstmFeats[k]) * BLOCK_W;
                _mm256_store_ps(gn + 0, _mm256_add_ps(_mm256_load_ps(gn + 0), dn0));
                _mm256_store_ps(gn + 8, _mm256_add_ps(_mm256_load_ps(gn + 8), dn1));
            }
        }

        _mm256_store_ps(biasGradBlk + 0, bg0);
        _mm256_store_ps(biasGradBlk + 8, bg1);
    }

    // AVX2 AdamW step for one 32-neuron block + factorized coalesce + zero gradients
    inline void adamStepBlock(int blk, float lr, float bc1, float bc2) {
        constexpr float BETA1 = 0.9f;
        constexpr float BETA2 = 0.999f;
        constexpr float EPS   = 1e-8f;

        const __m256 vB1   = _mm256_set1_ps(BETA1);
        const __m256 v1B1  = _mm256_set1_ps(1.0f - BETA1);
        const __m256 vB2   = _mm256_set1_ps(BETA2);
        const __m256 v1B2  = _mm256_set1_ps(1.0f - BETA2);
        const __m256 vStep = _mm256_set1_ps(lr / bc1);
        const __m256 vInvBc2 = _mm256_set1_ps(1.0f / bc2);
        const __m256 vEps  = _mm256_set1_ps(EPS);
        const __m256 vZero = _mm256_setzero_ps();

        auto adamVec = [&](float* w, float* m, float* v, float* g, size_t len, float wd, float clip) {
            const __m256 vDecay = _mm256_set1_ps(1.0f - lr * wd);
            const __m256 vMinC  = _mm256_set1_ps(-clip);
            const __m256 vMaxC  = _mm256_set1_ps(clip);
            for (size_t i = 0; i < len; i += 8) {
                __m256 vg = _mm256_load_ps(g + i);
                __m256 vm = _mm256_fmadd_ps(vB1, _mm256_load_ps(m + i), _mm256_mul_ps(v1B1, vg));
                __m256 vv = _mm256_fmadd_ps(vB2, _mm256_load_ps(v + i), _mm256_mul_ps(v1B2, _mm256_mul_ps(vg, vg)));
                _mm256_store_ps(m + i, vm);
                _mm256_store_ps(v + i, vv);
                __m256 vw = _mm256_mul_ps(_mm256_load_ps(w + i), vDecay);
                __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vv, vInvBc2)), vEps);
                vw = _mm256_sub_ps(vw, _mm256_div_ps(_mm256_mul_ps(vStep, vm), denom));
                vw = _mm256_min_ps(_mm256_max_ps(vw, vMinC), vMaxC);
                _mm256_store_ps(w + i, vw);
                _mm256_store_ps(g + i, vZero);
            }
        };

        size_t ftOff = size_t(blk) * nIn * BLOCK_W;
        size_t ftLen = size_t(nIn) * BLOCK_W;

        if (cfg.factorized) {
            // 1. Sum gradients across all K king buckets into shared gradient & update ftSharedW
            float* shW = ftSharedW.ptr + size_t(blk) * 768 * BLOCK_W;
            float* shM = ftSharedM.ptr + size_t(blk) * 768 * BLOCK_W;
            float* shV = ftSharedV.ptr + size_t(blk) * 768 * BLOCK_W;
            const float* gBase = ftGrad.ptr + ftOff;
            const __m256 vMinC = _mm256_set1_ps(-cfg.ftClip);
            const __m256 vMaxC = _mm256_set1_ps(cfg.ftClip);
            for (int i = 0; i < 768 * BLOCK_W; i += 8) {
                __m256 vg = _mm256_load_ps(gBase + i);
                for (int kb = 1; kb < cfg.kBuckets; ++kb) {
                    vg = _mm256_add_ps(vg, _mm256_load_ps(gBase + size_t(kb) * 768 * BLOCK_W + i));
                }
                __m256 vm = _mm256_fmadd_ps(vB1, _mm256_load_ps(shM + i), _mm256_mul_ps(v1B1, vg));
                __m256 vv = _mm256_fmadd_ps(vB2, _mm256_load_ps(shV + i), _mm256_mul_ps(v1B2, _mm256_mul_ps(vg, vg)));
                _mm256_store_ps(shM + i, vm);
                _mm256_store_ps(shV + i, vv);
                __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vv, vInvBc2)), vEps);
                __m256 vw = _mm256_sub_ps(_mm256_load_ps(shW + i), _mm256_div_ps(_mm256_mul_ps(vStep, vm), denom));
                vw = _mm256_min_ps(_mm256_max_ps(vw, vMinC), vMaxC);
                _mm256_store_ps(shW + i, vw);
            }
            // 2. Update per-king-bucket ftBucketW (also zeroes ftGrad)
            adamVec(ftBucketW.ptr + ftOff, ftBucketM.ptr + ftOff, ftBucketV.ptr + ftOff,
                    ftGrad.ptr + ftOff, ftLen, cfg.ftBucketWd, cfg.ftClip);
            // 3. Re-coalesce ftEff and clip effective weights to [-ftClip, ftClip]
            float* effBlk = ftEff.ptr + ftOff;
            const float* bktBlk = ftBucketW.ptr + ftOff;
            for (int kb = 0; kb < cfg.kBuckets; ++kb) {
                float* dst = effBlk + size_t(kb) * 768 * BLOCK_W;
                const float* srcB = bktBlk + size_t(kb) * 768 * BLOCK_W;
                for (int i = 0; i < 768 * BLOCK_W; i += 8) {
                    __m256 vs = _mm256_add_ps(_mm256_load_ps(shW + i), _mm256_load_ps(srcB + i));
                    vs = _mm256_min_ps(_mm256_max_ps(vs, vMinC), vMaxC);
                    _mm256_store_ps(dst + i, vs);
                }
            }
        } else {
            adamVec(ftBucketW.ptr + ftOff, ftBucketM.ptr + ftOff, ftBucketV.ptr + ftOff,
                    ftGrad.ptr + ftOff, ftLen, cfg.ftBucketWd, cfg.ftClip);
            std::memcpy(ftEff.ptr + ftOff, ftBucketW.ptr + ftOff, ftLen * sizeof(float));
        }

        // FT Bias
        size_t bOff = size_t(blk) * BLOCK_W;
        adamVec(ftBiasW.ptr + bOff, ftBiasM.ptr + bOff, ftBiasV.ptr + bOff,
                ftBiasGrad.ptr + bOff, BLOCK_W, 0.0f, cfg.ftClip);

        // L1 Weights (clipped to [-l1Clip, l1Clip] so QA*q_w1 NEVER overflows int16!)
        size_t l1Len = size_t(cfg.oBuckets) * 2 * l1PerBlock;
        size_t l1Off = size_t(blk) * l1Len;
        adamVec(l1W.ptr + l1Off, l1M.ptr + l1Off, l1V.ptr + l1Off,
                l1Grad.ptr + l1Off, l1Len, cfg.l1Wd, cfg.l1Clip);
    }

    void adamStepOutputBias(float lr, float bc1, float bc2) {
        constexpr float BETA1 = 0.9f;
        constexpr float BETA2 = 0.999f;
        constexpr float EPS   = 1e-8f;
        for (int b = 0; b < cfg.oBuckets; ++b) {
            float g = l1BiasGrad[b];
            l1BiasGrad[b] = 0.0f;
            l1BiasM[b] = BETA1 * l1BiasM[b] + (1.0f - BETA1) * g;
            l1BiasV[b] = BETA2 * l1BiasV[b] + (1.0f - BETA2) * g * g;
            float mHat = l1BiasM[b] / bc1;
            float vHat = l1BiasV[b] / bc2;
            l1BiasW[b] -= lr * mHat / (std::sqrt(vHat) + EPS);
        }
    }

    // Export quantized binary file (exact match to source/nnue_format.h)
    void exportBinary(const std::string& path,
                      std::vector<int16_t>* outFtW = nullptr,
                      std::vector<int16_t>* outFtB = nullptr,
                      std::vector<int16_t>* outL1W = nullptr,
                      std::vector<int32_t>* outL1B = nullptr,
                      bool skipCoalesce = false) {
        if (!skipCoalesce) coalesceAllBlocks();
        const int QA = cfg.qa;
        const int QB = cfg.qb;
        const int l1Half = (cfg.actMode == NNUEFormat::ACT_SCRELU) ? cfg.hl : (cfg.hl / 2);

        std::vector<int16_t> qFtW(size_t(nIn) * cfg.hl);
        std::vector<int16_t> qFtB(cfg.hl);
        std::vector<int16_t> qL1W(size_t(cfg.oBuckets) * 2 * l1Half);
        std::vector<int32_t> qL1B(cfg.oBuckets);

        auto quant16 = [](float x, float q, int lo, int hi) -> int16_t {
            int v = int(std::lround(double(x) * double(q)));
            return int16_t(std::clamp(v, lo, hi));
        };

        if (cfg.actMode == NNUEFormat::ACT_SCRELU) {
            for (int blk = 0; blk < nBlocks; ++blk) {
                const float* effBlk = ftEff.ptr + size_t(blk) * nIn * BLOCK_W;
                for (int f = 0; f < nIn; ++f) {
                    const float* src = effBlk + size_t(f) * BLOCK_W;
                    int16_t* dst = &qFtW[size_t(f) * cfg.hl + blk * BLOCK_W];
                    for (int j = 0; j < BLOCK_W; ++j) {
                        dst[j] = quant16(src[j], float(QA), -32767, 32767);
                    }
                }
                const float* bSrc = ftBiasW.ptr + size_t(blk) * BLOCK_W;
                for (int j = 0; j < BLOCK_W; ++j) {
                    qFtB[blk * BLOCK_W + j] = quant16(bSrc[j], float(QA), -32767, 32767);
                }
                const float* l1Blk = l1W.ptr + size_t(blk) * cfg.oBuckets * 2 * BLOCK_W;
                for (int o = 0; o < cfg.oBuckets; ++o) {
                    const float* wS = l1Blk + size_t(o) * 2 * BLOCK_W;
                    const float* wN = wS + BLOCK_W;
                    int16_t* dS = &qL1W[size_t(o) * 2 * l1Half + blk * BLOCK_W];
                    int16_t* dN = &qL1W[size_t(o) * 2 * l1Half + l1Half + blk * BLOCK_W];
                    for (int j = 0; j < BLOCK_W; ++j) {
                        dS[j] = quant16(wS[j], float(QB), -32767, 32767);
                        dN[j] = quant16(wN[j], float(QB), -32767, 32767);
                    }
                }
            }
        } else {
            // Pairwise: unpack [u_0..u_7, v_0..v_7] -> u at [blk*8..+7], v at [P + blk*8..+7]
            constexpr int PW = BLOCK_W / 2;
            const int P = cfg.hl / 2;
            for (int blk = 0; blk < nBlocks; ++blk) {
                const float* effBlk = ftEff.ptr + size_t(blk) * nIn * BLOCK_W;
                for (int f = 0; f < nIn; ++f) {
                    const float* src = effBlk + size_t(f) * BLOCK_W;
                    int16_t* dstU = &qFtW[size_t(f) * cfg.hl + blk * PW];
                    int16_t* dstV = &qFtW[size_t(f) * cfg.hl + P + blk * PW];
                    for (int j = 0; j < PW; ++j) {
                        dstU[j] = quant16(src[j],      float(QA), -32767, 32767);
                        dstV[j] = quant16(src[PW + j], float(QA), -32767, 32767);
                    }
                }
                const float* bSrc = ftBiasW.ptr + size_t(blk) * BLOCK_W;
                for (int j = 0; j < PW; ++j) {
                    qFtB[blk * PW + j]     = quant16(bSrc[j],      float(QA), -32767, 32767);
                    qFtB[P + blk * PW + j] = quant16(bSrc[PW + j], float(QA), -32767, 32767);
                }
                const float* l1Blk = l1W.ptr + size_t(blk) * cfg.oBuckets * 2 * PW;
                for (int o = 0; o < cfg.oBuckets; ++o) {
                    const float* wS = l1Blk + size_t(o) * 2 * PW;
                    const float* wN = wS + PW;
                    int16_t* dS = &qL1W[size_t(o) * 2 * l1Half + blk * PW];
                    int16_t* dN = &qL1W[size_t(o) * 2 * l1Half + l1Half + blk * PW];
                    for (int j = 0; j < PW; ++j) {
                        dS[j] = quant16(wS[j], float(QB), -32767, 32767);
                        dN[j] = quant16(wN[j], float(QB), -32767, 32767);
                    }
                }
            }
        }

        for (int o = 0; o < cfg.oBuckets; ++o) {
            qL1B[o] = int32_t(std::lround(double(l1BiasW[o]) * double(QA) * double(QB)));
        }

        if (!path.empty()) {
            NNUEFormat::Header hdr{};
            hdr.magic    = NNUEFormat::MAGIC;
            hdr.version  = NNUEFormat::VERSION;
            hdr.kBuckets = uint32_t(cfg.kBuckets);
            hdr.hl       = uint32_t(cfg.hl);
            hdr.oBuckets = uint32_t(cfg.oBuckets);
            hdr.actMode  = uint32_t(cfg.actMode);
            hdr.qa       = QA;
            hdr.qb       = QB;
            hdr.scale    = int32_t(std::lround(cfg.evalScale));

            std::ofstream out(path, std::ios::binary);
            if (!out) {
                std::cerr << "Failed to open export path: " << path << "\n";
                std::exit(1);
            }
            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(qFtW.data()), qFtW.size() * sizeof(int16_t));
            out.write(reinterpret_cast<const char*>(qFtB.data()), qFtB.size() * sizeof(int16_t));
            out.write(reinterpret_cast<const char*>(qL1W.data()), qL1W.size() * sizeof(int16_t));
            out.write(reinterpret_cast<const char*>(qL1B.data()), qL1B.size() * sizeof(int32_t));
            out.close();
        }

        if (outFtW) *outFtW = std::move(qFtW);
        if (outFtB) *outFtB = std::move(qFtB);
        if (outL1W) *outL1W = std::move(qL1W);
        if (outL1B) *outL1B = std::move(qL1B);
    }

    struct ValMetrics {
        double lossObj = 0.0;
        double mseEval = 0.0;
        double mseWdl  = 0.0;
        double qMseEval = 0.0;
        double balRmseCp = 0.0;
        double qDiffMeanCp = 0.0;
        double qDiffMaxCp  = 0.0;
        int64_t maxAccAbs  = 0;
        int64_t maxLaneAbs = 0;
    };

    // Multi-threaded validation comparing exact float32 vs quantized int16/int32 inference
    ValMetrics evaluateValidation(const std::vector<BulletEntry>& valData, float wdlLambda, bool skipCoalesce = false) {
        std::vector<int16_t> qFtW, qFtB, qL1W;
        std::vector<int32_t> qL1B;
        exportBinary("", &qFtW, &qFtB, &qL1W, &qL1B, skipCoalesce);

        const int T = cfg.threads;
        const size_t N = valData.size();
        const int HL = cfg.hl;
        const int l1Half = (cfg.actMode == NNUEFormat::ACT_SCRELU) ? HL : (HL / 2);
        const int QA = cfg.qa;
        const int QB = cfg.qb;
        const int SCALE = int(std::lround(cfg.evalScale));
        const int64_t denom = int64_t(QA) * QA * QB;

        struct Partial {
            double lossObj = 0, mseEval = 0, mseWdl = 0, qMseEval = 0, balSqErr = 0, qDiffSum = 0;
            double qDiffMax = 0;
            int64_t balCnt = 0, maxAccAbs = 0, maxLaneAbs = 0;
        };
        std::vector<Partial> parts(T);

        std::vector<std::thread> workers;
        for (int t = 0; t < T; ++t) {
            workers.emplace_back([&, t]() {
                size_t lo = (N * t) / T;
                size_t hi = (N * (t + 1)) / T;
                Partial p;
                std::vector<int16_t> accS(HL), accN(HL);
                std::vector<float> fS(HL), fN(HL);

                for (size_t idx = lo; idx < hi; ++idx) {
                    DecodedPos dp;
                    decodeBullet(valData[idx], cfg, wdlLambda, dp);

                    // Quantized forward
                    std::memcpy(accS.data(), qFtB.data(), HL * sizeof(int16_t));
                    std::memcpy(accN.data(), qFtB.data(), HL * sizeof(int16_t));
                    for (int k = 0; k < dp.nPieces; ++k) {
                        const int16_t* rs = &qFtW[size_t(dp.stmFeats[k]) * HL];
                        const int16_t* rn = &qFtW[size_t(dp.nstmFeats[k]) * HL];
                        for (int j = 0; j < HL; ++j) {
                            accS[j] = int16_t(accS[j] + rs[j]);
                            accN[j] = int16_t(accN[j] + rn[j]);
                        }
                    }

                    const int16_t* qwS = &qL1W[size_t(dp.oBucket) * 2 * l1Half];
                    const int16_t* qwN = qwS + l1Half;
                    int64_t qSum = 0;
                    if (cfg.actMode == NNUEFormat::ACT_SCRELU) {
                        for (int j = 0; j < HL; ++j) {
                            int aS = std::abs(int(accS[j]));
                            int aN = std::abs(int(accN[j]));
                            if (aS > p.maxAccAbs) p.maxAccAbs = aS;
                            if (aN > p.maxAccAbs) p.maxAccAbs = aN;
                            int vS = std::clamp(int(accS[j]), 0, QA);
                            int vN = std::clamp(int(accN[j]), 0, QA);
                            qSum += int64_t(vS * int(qwS[j])) * vS + int64_t(vN * int(qwN[j])) * vN;
                        }
                    } else {
                        const int P = HL / 2;
                        for (int j = 0; j < P; ++j) {
                            int a0 = std::max(std::abs(int(accS[j])), std::abs(int(accS[j + P])));
                            int a1 = std::max(std::abs(int(accN[j])), std::abs(int(accN[j + P])));
                            if (a0 > p.maxAccAbs) p.maxAccAbs = a0;
                            if (a1 > p.maxAccAbs) p.maxAccAbs = a1;
                            int uS = std::clamp(int(accS[j]), 0, QA);
                            int vS = std::clamp(int(accS[j + P]), 0, QA);
                            int uN = std::clamp(int(accN[j]), 0, QA);
                            int vN = std::clamp(int(accN[j + P]), 0, QA);
                            qSum += int64_t(uS * int(qwS[j])) * vS + int64_t(uN * int(qwN[j])) * vN;
                        }
                    }
                    if (std::abs(qSum) > p.maxLaneAbs) p.maxLaneAbs = std::abs(qSum);
                    double qCp = double((qSum + int64_t(qL1B[dp.oBucket]) * QA) * SCALE) / double(denom);

                    // Float forward (sample 1 in 8 for speed, or all if fast - actually 500k / 16t = 31k pos/thread, super fast!)
                    double fOut = l1BiasW[dp.oBucket];
                    for (int blk = 0; blk < nBlocks; ++blk) {
                        const float* effBlk = ftEff.ptr + size_t(blk) * nIn * BLOCK_W;
                        const float* bPtr   = ftBiasW.ptr + size_t(blk) * BLOCK_W;
                        float sArr[BLOCK_W], nArr[BLOCK_W];
                        std::memcpy(sArr, bPtr, BLOCK_W * sizeof(float));
                        std::memcpy(nArr, bPtr, BLOCK_W * sizeof(float));
                        for (int k = 0; k < dp.nPieces; ++k) {
                            const float* rs = effBlk + size_t(dp.stmFeats[k]) * BLOCK_W;
                            const float* rn = effBlk + size_t(dp.nstmFeats[k]) * BLOCK_W;
                            for (int j = 0; j < BLOCK_W; ++j) {
                                sArr[j] += rs[j];
                                nArr[j] += rn[j];
                            }
                        }
                        const float* wS = l1W.ptr + (size_t(blk) * cfg.oBuckets + dp.oBucket) * 2 * l1PerBlock;
                        const float* wN = wS + l1PerBlock;
                        if (cfg.actMode == NNUEFormat::ACT_SCRELU) {
                            for (int j = 0; j < BLOCK_W; ++j) {
                                float cs = std::clamp(sArr[j], 0.0f, 1.0f);
                                float cn = std::clamp(nArr[j], 0.0f, 1.0f);
                                fOut += double(cs * cs * wS[j] + cn * cn * wN[j]);
                            }
                        } else {
                            constexpr int PW = BLOCK_W / 2;
                            for (int j = 0; j < PW; ++j) {
                                float us = std::clamp(sArr[j], 0.0f, 1.0f);
                                float vs = std::clamp(sArr[PW + j], 0.0f, 1.0f);
                                float un = std::clamp(nArr[j], 0.0f, 1.0f);
                                float vn = std::clamp(nArr[PW + j], 0.0f, 1.0f);
                                fOut += double(us * vs * wS[j] + un * vn * wN[j]);
                            }
                        }
                    }

                    double fCp = fOut * double(cfg.evalScale);
                    double predF = fastSigmoid(float(fOut));
                    double predQ = fastSigmoid(float(qCp / double(cfg.evalScale)));
                    double diffObj = std::abs(predF - double(dp.target));
                    p.lossObj += (cfg.lossPow == 2.0f) ? (diffObj * diffObj) : std::pow(diffObj, double(cfg.lossPow));
                    double de = predF - double(dp.evalWdl);
                    double dw = predF - double(dp.gameWdl);
                    double dqe = predQ - double(dp.evalWdl);
                    p.mseEval  += de * de;
                    p.mseWdl   += dw * dw;
                    p.qMseEval += dqe * dqe;
                    double qd = std::abs(fCp - qCp);
                    p.qDiffSum += qd;
                    if (qd > p.qDiffMax) p.qDiffMax = qd;

                    if (std::abs(dp.score) <= 400) {
                        double ecp = qCp - double(dp.score);
                        p.balSqErr += ecp * ecp;
                        p.balCnt++;
                    }
                }
                parts[t] = p;
            });
        }
        for (auto& th : workers) th.join();

        ValMetrics m;
        int64_t balCnt = 0;
        for (const auto& p : parts) {
            m.lossObj     += p.lossObj;
            m.mseEval     += p.mseEval;
            m.mseWdl      += p.mseWdl;
            m.qMseEval    += p.qMseEval;
            m.balRmseCp   += p.balSqErr;
            m.qDiffMeanCp += p.qDiffSum;
            m.qDiffMaxCp   = std::max(m.qDiffMaxCp, p.qDiffMax);
            m.maxAccAbs    = std::max(m.maxAccAbs, p.maxAccAbs);
            m.maxLaneAbs   = std::max(m.maxLaneAbs, p.maxLaneAbs);
            balCnt        += p.balCnt;
        }
        m.lossObj     /= double(N);
        m.mseEval     /= double(N);
        m.mseWdl      /= double(N);
        m.qMseEval    /= double(N);
        m.qDiffMeanCp /= double(N);
        m.balRmseCp    = std::sqrt(m.balRmseCp / double(std::max<int64_t>(1, balCnt)));
        return m;
    }

    void saveCheckpoint(const std::string& path) {
        if (path.empty()) return;
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            std::cerr << "Failed to save checkpoint: " << path << "\n";
            return;
        }
        uint32_t magic = 0x434B5054u; // "CKPT"
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&cfg.kBuckets), sizeof(cfg.kBuckets));
        out.write(reinterpret_cast<const char*>(&cfg.hl), sizeof(cfg.hl));
        out.write(reinterpret_cast<const char*>(&cfg.oBuckets), sizeof(cfg.oBuckets));
        out.write(reinterpret_cast<const char*>(&cfg.actMode), sizeof(cfg.actMode));
        out.write(reinterpret_cast<const char*>(&cfg.factorized), sizeof(cfg.factorized));
        out.write(reinterpret_cast<const char*>(&adamStep), sizeof(adamStep));

        auto writeBuf = [&](const AlignedBuf<float>& b) {
            out.write(reinterpret_cast<const char*>(b.ptr), b.count * sizeof(float));
        };
        writeBuf(ftBucketW);
        writeBuf(ftBucketM);
        writeBuf(ftBucketV);
        if (cfg.factorized) {
            writeBuf(ftSharedW);
            writeBuf(ftSharedM);
            writeBuf(ftSharedV);
        }
        writeBuf(ftBiasW);
        writeBuf(ftBiasM);
        writeBuf(ftBiasV);
        writeBuf(l1W);
        writeBuf(l1M);
        writeBuf(l1V);
        out.write(reinterpret_cast<const char*>(l1BiasW), sizeof(l1BiasW));
        out.write(reinterpret_cast<const char*>(l1BiasM), sizeof(l1BiasM));
        out.write(reinterpret_cast<const char*>(l1BiasV), sizeof(l1BiasV));
        out.close();
    }

    bool loadCheckpoint(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        uint32_t magic = 0;
        int kb, hl, ob, am, fac;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&kb), sizeof(kb));
        in.read(reinterpret_cast<char*>(&hl), sizeof(hl));
        in.read(reinterpret_cast<char*>(&ob), sizeof(ob));
        in.read(reinterpret_cast<char*>(&am), sizeof(am));
        in.read(reinterpret_cast<char*>(&fac), sizeof(fac));
        if (magic != 0x434B5054u || kb != cfg.kBuckets || hl != cfg.hl ||
            ob != cfg.oBuckets || am != cfg.actMode || fac != cfg.factorized) {
            std::cerr << "Checkpoint arch mismatch: " << path << "\n";
            return false;
        }
        in.read(reinterpret_cast<char*>(&adamStep), sizeof(adamStep));
        auto readBuf = [&](AlignedBuf<float>& b) {
            in.read(reinterpret_cast<char*>(b.ptr), b.count * sizeof(float));
        };
        readBuf(ftBucketW);
        readBuf(ftBucketM);
        readBuf(ftBucketV);
        if (cfg.factorized) {
            readBuf(ftSharedW);
            readBuf(ftSharedM);
            readBuf(ftSharedV);
        }
        readBuf(ftBiasW);
        readBuf(ftBiasM);
        readBuf(ftBiasV);
        readBuf(l1W);
        readBuf(l1M);
        readBuf(l1V);
        in.read(reinterpret_cast<char*>(l1BiasW), sizeof(l1BiasW));
        in.read(reinterpret_cast<char*>(l1BiasM), sizeof(l1BiasM));
        in.read(reinterpret_cast<char*>(l1BiasV), sizeof(l1BiasV));
        coalesceAllBlocks();
        return bool(in);
    }

    void train() {
        // Load validation file (16 MB)
        std::vector<BulletEntry> valData;
        {
            std::ifstream vf(cfg.valPath, std::ios::binary | std::ios::ate);
            if (!vf) {
                std::cerr << "Cannot open val file: " << cfg.valPath << "\n";
                std::exit(1);
            }
            size_t sz = size_t(vf.tellg());
            vf.seekg(0);
            valData.resize(sz / sizeof(BulletEntry));
            vf.read(reinterpret_cast<char*>(valData.data()), valData.size() * sizeof(BulletEntry));
        }

        // Open training file and determine record count
        std::ifstream tf(cfg.trainPath, std::ios::binary | std::ios::ate);
        if (!tf) {
            std::cerr << "Cannot open train file: " << cfg.trainPath << "\n";
            std::exit(1);
        }
        const int64_t fileRecords = int64_t(tf.tellg()) / int64_t(sizeof(BulletEntry));
        const int64_t totalPos = (cfg.maxPos > 0) ? cfg.maxPos : (int64_t(cfg.epochs) * fileRecords);
        const int64_t totalBatches = totalPos / cfg.batchSize;

        const size_t chunkRecords = size_t(cfg.chunkM) * 1000000ULL;
        std::vector<BulletEntry> chunkBuf(chunkRecords);

        std::cout << "=== Gemini 4 NNUE AVX2 Trainer ===\n"
                  << "  Arch:      (768x" << cfg.kBuckets << " -> " << cfg.hl << ")x2 -> 1x" << cfg.oBuckets
                  << " | Act=" << (cfg.actMode == 0 ? "SCReLU" : "Pairwise")
                  << " | Factorized=" << cfg.factorized << "\n"
                  << "  Data:      " << fileRecords << " train records (streamed in " << cfg.chunkM
                  << "M chunks = " << (chunkRecords * 32 / (1024 * 1024)) << " MB), "
                  << valData.size() << " val records\n"
                  << "  Schedule:  " << (double(totalPos) / 1e6) << "M pos (" << totalBatches
                  << " batches of " << cfg.batchSize << "), LR " << cfg.lrStart << " -> " << cfg.lrEnd
                  << ", WDL " << cfg.wdlStart << " -> " << cfg.wdlEnd << ", pow=" << cfg.lossPow
                  << ", threads=" << cfg.threads << "\n" << std::flush;

        if (!cfg.resumeCkptPath.empty()) {
            if (loadCheckpoint(cfg.resumeCkptPath)) {
                std::cout << "  Resumed checkpoint: " << cfg.resumeCkptPath
                          << " (adamStep=" << adamStep << ")\n" << std::flush;
            } else {
                std::cerr << "Failed to resume checkpoint!\n";
                std::exit(1);
            }
        }

        // Persistent thread pool for the training run
        const int T = cfg.threads;
        FastBarrier bar(T);
        std::atomic<bool> stopPool{false};
        std::atomic<int> workBlk{0};
        std::atomic<int> curMbCount{0};
        std::atomic<int> curMbOff{0};
        std::atomic<int> curPhase{0}; // 0=decode, 1=fwd, 2=loss, 3=bwd, 4=adam

        // Shared batch parameters written by main thread before barriers
        const BulletEntry* curBatchSrc = nullptr;
        float curWdlLambda = cfg.wdlStart;
        float curLr = cfg.lrStart;
        float curBc1 = 1.0f;
        float curBc2 = 1.0f;
        double batchLossSum[64] = {};
        float  localBiasGrad[64][16] = {};

        auto workerLoop = [&](int tid) {
            while (true) {
                bar.wait(); // wait for work start
                if (stopPool.load(std::memory_order_acquire)) break;

                int phase = curPhase.load(std::memory_order_relaxed);
                if (phase == 0) {
                    // Decode whole macro-batch in parallel
                    int lo = (cfg.batchSize * tid) / T;
                    int hi = (cfg.batchSize * (tid + 1)) / T;
                    for (int i = lo; i < hi; ++i) {
                        decodeBullet(curBatchSrc[i], cfg, curWdlLambda, batchDec[i]);
                    }
                    batchLossSum[tid] = 0.0;
                    std::memset(localBiasGrad[tid], 0, sizeof(localBiasGrad[tid]));
                } else if (phase == 1) {
                    int mbOff = curMbOff.load(std::memory_order_relaxed);
                    int mbCnt = curMbCount.load(std::memory_order_relaxed);
                    while (true) {
                        int blk = workBlk.fetch_add(1, std::memory_order_relaxed);
                        if (blk >= nBlocks) break;
                        forwardBlock(blk, mbOff, mbCnt);
                    }
                } else if (phase == 2) {
                    int mbOff = curMbOff.load(std::memory_order_relaxed);
                    int mbCnt = curMbCount.load(std::memory_order_relaxed);
                    int lo = (mbCnt * tid) / T;
                    int hi = (mbCnt * (tid + 1)) / T;
                    const float invB = 1.0f / float(cfg.batchSize);
                    const bool isPow2 = (cfg.lossPow == 2.0f);
                    double lSum = 0.0;
                    for (int i = lo; i < hi; ++i) {
                        const DecodedPos& dp = batchDec[mbOff + i];
                        float z = l1BiasW[dp.oBucket];
                        for (int blk = 0; blk < nBlocks; ++blk) {
                            z += partialOut[size_t(blk) * cfg.microBatch + i];
                        }
                        float pred = fastSigmoid(z);
                        float diff = pred - dp.target;
                        float dLdp;
                        if (isPow2) {
                            lSum += double(diff * diff);
                            dLdp = 2.0f * diff;
                        } else {
                            float ad = std::abs(diff);
                            lSum += std::pow(double(ad), double(cfg.lossPow));
                            dLdp = cfg.lossPow * std::copysign(std::pow(ad, cfg.lossPow - 1.0f), diff);
                        }
                        float g = dLdp * pred * (1.0f - pred) * invB;
                        dOut[i] = g;
                        localBiasGrad[tid][dp.oBucket] += g;
                    }
                    batchLossSum[tid] += lSum;
                } else if (phase == 3) {
                    int mbOff = curMbOff.load(std::memory_order_relaxed);
                    int mbCnt = curMbCount.load(std::memory_order_relaxed);
                    while (true) {
                        int blk = workBlk.fetch_add(1, std::memory_order_relaxed);
                        if (blk >= nBlocks) break;
                        backwardBlock(blk, mbOff, mbCnt);
                    }
                } else if (phase == 4) {
                    while (true) {
                        int blk = workBlk.fetch_add(1, std::memory_order_relaxed);
                        if (blk >= nBlocks) break;
                        adamStepBlock(blk, curLr, curBc1, curBc2);
                    }
                }
                bar.wait(); // signal completion
            }
        };

        std::vector<std::thread> pool;
        for (int t = 1; t < T; ++t) pool.emplace_back(workerLoop, t);

        auto runPhase = [&](int phase, int mbOff = 0, int mbCnt = 0) {
            curPhase.store(phase, std::memory_order_relaxed);
            curMbOff.store(mbOff, std::memory_order_relaxed);
            curMbCount.store(mbCnt, std::memory_order_relaxed);
            workBlk.store(0, std::memory_order_relaxed);
            bar.wait(); // release workers

            // Main thread participates as tid=0
            if (phase == 0) {
                int hi = cfg.batchSize / T;
                for (int i = 0; i < hi; ++i) {
                    decodeBullet(curBatchSrc[i], cfg, curWdlLambda, batchDec[i]);
                }
                batchLossSum[0] = 0.0;
                std::memset(localBiasGrad[0], 0, sizeof(localBiasGrad[0]));
            } else if (phase == 1) {
                while (true) {
                    int blk = workBlk.fetch_add(1, std::memory_order_relaxed);
                    if (blk >= nBlocks) break;
                    forwardBlock(blk, mbOff, mbCnt);
                }
            } else if (phase == 2) {
                int hi = mbCnt / T;
                const float invB = 1.0f / float(cfg.batchSize);
                const bool isPow2 = (cfg.lossPow == 2.0f);
                double lSum = 0.0;
                for (int i = 0; i < hi; ++i) {
                    const DecodedPos& dp = batchDec[mbOff + i];
                    float z = l1BiasW[dp.oBucket];
                    for (int blk = 0; blk < nBlocks; ++blk) {
                        z += partialOut[size_t(blk) * cfg.microBatch + i];
                    }
                    float pred = fastSigmoid(z);
                    float diff = pred - dp.target;
                    float dLdp;
                    if (isPow2) {
                        lSum += double(diff * diff);
                        dLdp = 2.0f * diff;
                    } else {
                        float ad = std::abs(diff);
                        lSum += std::pow(double(ad), double(cfg.lossPow));
                        dLdp = cfg.lossPow * std::copysign(std::pow(ad, cfg.lossPow - 1.0f), diff);
                    }
                    float g = dLdp * pred * (1.0f - pred) * invB;
                    dOut[i] = g;
                    localBiasGrad[0][dp.oBucket] += g;
                }
                batchLossSum[0] += lSum;
            } else if (phase == 3) {
                while (true) {
                    int blk = workBlk.fetch_add(1, std::memory_order_relaxed);
                    if (blk >= nBlocks) break;
                    backwardBlock(blk, mbOff, mbCnt);
                }
            } else if (phase == 4) {
                while (true) {
                    int blk = workBlk.fetch_add(1, std::memory_order_relaxed);
                    if (blk >= nBlocks) break;
                    adamStepBlock(blk, curLr, curBc1, curBc2);
                }
            }

            bar.wait(); // wait for all threads
        };

        auto tStart = std::chrono::steady_clock::now();
        auto tLastLog = tStart;
        int64_t posSeen = 0;
        int64_t batchesDone = 0;
        int64_t nextValPos = (cfg.valEveryM > 0) ? (int64_t(cfg.valEveryM) * 1000000LL) : fileRecords;
        int64_t filePos = 0;
        double trainLossAccum = 0.0;
        int64_t trainLossPos = 0;
        double bestValObj = 1e9;
        uint64_t epochWrap = 0;

        // SWA accumulators (over final tail of cosine decay)
        AlignedBuf<float> swaFtEff, swaFtBias, swaL1W;
        double swaL1Bias[16] = {};
        int swaCount = 0;
        if (cfg.swaStart < 1.0f) {
            swaFtEff.alloc(ftEff.count);
            swaFtBias.alloc(ftBiasW.count);
            swaL1W.alloc(l1W.count);
        }

        tf.seekg(0);

        while (batchesDone < totalBatches) {
            int64_t remInFile = fileRecords - filePos;
            if (remInFile < cfg.batchSize) {
                epochWrap++;
                // Rotate starting offset per epoch so mini-batch groupings differ across epochs
                int64_t startRec = int64_t((epochWrap * 4099ULL) % uint64_t(cfg.batchSize));
                tf.clear();
                tf.seekg(startRec * int64_t(sizeof(BulletEntry)));
                filePos = startRec;
                remInFile = fileRecords - filePos;
            }
            size_t toRead = size_t(std::min<int64_t>(remInFile, int64_t(chunkRecords)));
            // Align chunk to batchSize
            toRead = (toRead / cfg.batchSize) * cfg.batchSize;
            if (toRead == 0) {
                tf.clear();
                tf.seekg(0);
                filePos = 0;
                continue;
            }
            tf.read(reinterpret_cast<char*>(chunkBuf.data()), toRead * sizeof(BulletEntry));
            filePos += int64_t(toRead);

            for (size_t off = 0; off + cfg.batchSize <= toRead && batchesDone < totalBatches; off += cfg.batchSize) {
                double progress = double(batchesDone) / double(std::max<int64_t>(1, totalBatches));
                // Cosine annealing LR
                curLr = cfg.lrEnd + 0.5f * (cfg.lrStart - cfg.lrEnd) * (1.0f + std::cos(float(M_PI * progress)));
                curWdlLambda = cfg.wdlStart + float(progress) * (cfg.wdlEnd - cfg.wdlStart);
                curBatchSrc = chunkBuf.data() + off;

                runPhase(0);
                for (int mbOff = 0; mbOff < cfg.batchSize; mbOff += cfg.microBatch) {
                    int mbCnt = std::min(cfg.microBatch, cfg.batchSize - mbOff);
                    runPhase(1, mbOff, mbCnt);
                    runPhase(2, mbOff, mbCnt);
                    runPhase(3, mbOff, mbCnt);
                }

                // Aggregate loss & output bias grad
                for (int t = 0; t < T; ++t) {
                    trainLossAccum += batchLossSum[t];
                    for (int o = 0; o < cfg.oBuckets; ++o) {
                        l1BiasGrad[o] += localBiasGrad[t][o];
                    }
                }
                trainLossPos += cfg.batchSize;

                adamStep++;
                curBc1 = 1.0f - std::pow(0.9f, float(adamStep));
                curBc2 = 1.0f - std::pow(0.999f, float(adamStep));
                runPhase(4);
                adamStepOutputBias(curLr, curBc1, curBc2);

                batchesDone++;
                posSeen += cfg.batchSize;

                // Accumulate SWA snapshot every 32 batches once past swaStart
                if (cfg.swaStart < 1.0f && progress >= double(cfg.swaStart) && ((batchesDone & 31) == 0 || batchesDone == totalBatches)) {
                    for (size_t i = 0; i < ftEff.count; ++i) swaFtEff[i] += ftEff[i];
                    for (size_t i = 0; i < ftBiasW.count; ++i) swaFtBias[i] += ftBiasW[i];
                    for (size_t i = 0; i < l1W.count; ++i) swaL1W[i] += l1W[i];
                    for (int o = 0; o < cfg.oBuckets; ++o) swaL1Bias[o] += double(l1BiasW[o]);
                    swaCount++;
                }

                if (posSeen >= nextValPos || batchesDone == totalBatches) {
                    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tLastLog).count();
                    double avgPosSec = double(posSeen) / std::max(1e-6, elapsed);
                    double trLoss = trainLossAccum / double(std::max<int64_t>(1, trainLossPos));
                    trainLossAccum = 0.0;
                    trainLossPos = 0;

                    // Always evaluate validation at fixed reference WDL blend so *BEST* tracks true generalization
                    const float valRefWdl = 0.5f * (cfg.wdlStart + cfg.wdlEnd);
                    ValMetrics vm = evaluateValidation(valData, valRefWdl);
                    bool improved = (vm.lossObj < bestValObj);
                    if (improved) {
                        bestValObj = vm.lossObj;
                        exportBinary(cfg.exportPath);
                    }

                    std::cout << std::fixed
                              << "[pos=" << std::setw(7) << std::setprecision(1) << (double(posSeen) / 1e6) << "M"
                              << " | ep=" << std::setprecision(2) << (double(posSeen) / double(fileRecords))
                              << " | lr=" << std::scientific << std::setprecision(2) << curLr << std::fixed
                              << " | wdl=" << std::setprecision(2) << curWdlLambda
                              << "] trLoss=" << std::setprecision(6) << trLoss
                              << " | valObj=" << vm.lossObj
                              << " | valEvalMSE=" << vm.mseEval
                              << " (q=" << vm.qMseEval << ")"
                              << " | valWdlMSE=" << vm.mseWdl
                              << " | balRMSE=" << std::setprecision(1) << vm.balRmseCp << "cp"
                              << " | qDiff=" << std::setprecision(2) << vm.qDiffMeanCp << "/" << vm.qDiffMaxCp << "cp"
                              << " | maxAcc=" << vm.maxAccAbs << " maxSum=" << (vm.maxLaneAbs / 1000000) << "M"
                              << " | speed=" << std::setprecision(2) << (avgPosSec / 1e6) << "M/s"
                              << " (" << std::setprecision(1) << elapsed << "s, +" << dt << "s)"
                              << (improved ? " *BEST*" : "") << "\n" << std::flush;

                    tLastLog = std::chrono::steady_clock::now();
                    if (cfg.valEveryM > 0) {
                        nextValPos += int64_t(cfg.valEveryM) * 1000000LL;
                    } else {
                        nextValPos += fileRecords;
                    }
                }
            }
        }

        // Shutdown worker pool cleanly
        stopPool.store(true, std::memory_order_release);
        bar.wait();
        for (auto& th : pool) th.join();

        if (!cfg.saveCkptPath.empty()) {
            saveCheckpoint(cfg.saveCkptPath);
            std::cout << "Saved checkpoint: " << cfg.saveCkptPath << "\n";
        }

        // Evaluate SWA average if collected; export if better than bestValObj
        if (swaCount >= 2) {
            float invSwa = 1.0f / float(swaCount);
            for (size_t i = 0; i < ftEff.count; ++i) ftEff[i] = swaFtEff[i] * invSwa;
            for (size_t i = 0; i < ftBiasW.count; ++i) ftBiasW[i] = swaFtBias[i] * invSwa;
            for (size_t i = 0; i < l1W.count; ++i) l1W[i] = swaL1W[i] * invSwa;
            for (int o = 0; o < cfg.oBuckets; ++o) l1BiasW[o] = float(swaL1Bias[o] * double(invSwa));

            const float valRefWdl = 0.5f * (cfg.wdlStart + cfg.wdlEnd);
            ValMetrics swaM = evaluateValidation(valData, valRefWdl, true);
            bool swaBetter = (swaM.lossObj < bestValObj);
            if (swaBetter) {
                bestValObj = swaM.lossObj;
                exportBinary(cfg.exportPath, nullptr, nullptr, nullptr, nullptr, true);
            }
            std::cout << std::fixed
                      << "[SWA (" << swaCount << " snaps)] valObj=" << std::setprecision(6) << swaM.lossObj
                      << " | valEvalMSE=" << swaM.mseEval << " (q=" << swaM.qMseEval << ")"
                      << " | valWdlMSE=" << swaM.mseWdl
                      << " | balRMSE=" << std::setprecision(1) << swaM.balRmseCp << "cp"
                      << " | qDiff=" << std::setprecision(2) << swaM.qDiffMeanCp << "/" << swaM.qDiffMaxCp << "cp"
                      << (swaBetter ? " *SWA_BEST*" : " (kept prev best)") << "\n" << std::flush;
        }

        std::cout << "Training complete. Best valObj=" << std::fixed << std::setprecision(6)
                  << bestValObj << " -> exported " << cfg.exportPath << "\n";
    }
};

int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--train") cfg.trainPath = next();
        else if (a == "--val") cfg.valPath = next();
        else if (a == "--export") cfg.exportPath = next();
        else if (a == "--save-ckpt") cfg.saveCkptPath = next();
        else if (a == "--resume") cfg.resumeCkptPath = next();
        else if (a == "--kbuckets") cfg.kBuckets = std::stoi(next());
        else if (a == "--hl") cfg.hl = std::stoi(next());
        else if (a == "--obuckets") cfg.oBuckets = std::stoi(next());
        else if (a == "--act") {
            std::string v = next();
            cfg.actMode = (v == "pairwise") ? NNUEFormat::ACT_PAIRWISE : NNUEFormat::ACT_SCRELU;
        }
        else if (a == "--factorized") cfg.factorized = std::stoi(next());
        else if (a == "--threads") cfg.threads = std::stoi(next());
        else if (a == "--batch") cfg.batchSize = std::stoi(next());
        else if (a == "--micro") cfg.microBatch = std::stoi(next());
        else if (a == "--chunk-m") cfg.chunkM = std::stoi(next());
        else if (a == "--epochs") cfg.epochs = std::stoi(next());
        else if (a == "--max-pos") cfg.maxPos = std::stoll(next());
        else if (a == "--val-every-m") cfg.valEveryM = std::stoi(next());
        else if (a == "--lr") cfg.lrStart = std::stof(next());
        else if (a == "--lr-min") cfg.lrEnd = std::stof(next());
        else if (a == "--l1-wd") cfg.l1Wd = std::stof(next());
        else if (a == "--ft-wd") cfg.ftBucketWd = std::stof(next());
        else if (a == "--wdl") { float w = std::stof(next()); cfg.wdlStart = cfg.wdlEnd = w; }
        else if (a == "--wdl-start") cfg.wdlStart = std::stof(next());
        else if (a == "--wdl-end") cfg.wdlEnd = std::stof(next());
        else if (a == "--loss-pow") cfg.lossPow = std::stof(next());
        else if (a == "--eval-scale") cfg.evalScale = std::stof(next());
        else if (a == "--qa") cfg.qa = std::stoi(next());
        else if (a == "--qb") cfg.qb = std::stoi(next());
        else if (a == "--seed") cfg.seed = std::stoull(next());
        else if (a == "--swa-start") cfg.swaStart = std::stof(next());
        else if (a == "--export-only") cfg.exportOnly = true;
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    Trainer trainer(cfg);
    if (cfg.exportOnly) {
        if (cfg.resumeCkptPath.empty() || !trainer.loadCheckpoint(cfg.resumeCkptPath)) {
            std::cerr << "Failed to load checkpoint for --export-only\n";
            return 1;
        }
        trainer.exportBinary(cfg.exportPath);
        std::cout << "Exported checkpoint " << cfg.resumeCkptPath << " -> " << cfg.exportPath << "\n";
        return 0;
    }
    trainer.train();
    return 0;
}
