// Fast Multi-Threaded AVX2 Deep Residual NNUE Trainer (Strictly Offline, CPU-Only)
// Architecture (NNUEFormat VERSION=2):
//   Input: (768 x K_BUCKETS -> HL) x 2 (horizontally mirrored, Batch-Coalesced Factorized FT)
//   Dual-Path Head (per O_BUCKETS=8 piece-count buckets):
//     1) Direct SCReLU Skip:   sum(clamp(acc,0,1)^2 * w_skip[ob])
//     2) Deep 3-Layer Head:    Pairwise(acc) [HL] -> L1 [16, SCReLU] -> L2 [32, SCReLU] -> L3 [1]
//   Output = b_out[ob] + skip + deep
// Exact float32 + quantized (QA=181, QB=512 skip; uint8xint8 Q0=128, Q1=Q2=64, Q3=512 deep) validation!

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

static constexpr int BLOCK_W = 16; // 16 floats = 1 cache line (Pairwise: u=[0..7], v=[8..15])
static constexpr int PW_BLK  = 8;  // 8 pairwise products per block per perspective
static constexpr int H1      = 16;
static constexpr int H2      = 32;
static constexpr int MAX_OB  = 8;

struct Config {
    std::string trainPath  = "resources/datasets/test80-train-100m.bullet";
    std::string valPath    = "resources/datasets/test80-val-500k.bullet";
    std::string exportPath = "source/nnue_weights.bin";
    std::string saveCkptPath;
    std::string resumeCkptPath;

    int kBuckets   = 10;
    int hl         = 512;
    int oBuckets   = 8;
    int factorized = 1;
    int threads    = 12;

    int batchSize  = 16384;
    int microBatch = 512;
    int chunkM     = 4;
    int epochs     = 10;
    int64_t maxPos = 0;
    int valEveryM  = 50;

    float lrStart  = 0.0025f;
    float lrEnd    = 0.00003f;
    float ftBucketWd = 0.0f;
    float deepWd   = 0.0f;
    float wdlStart = 0.20f;
    float wdlEnd   = 0.25f;
    float lossPow  = 2.0f;
    float evalScale = 400.0f;
    float ftClip   = 3.9f;
    float l1Clip   = 1.98f;
    float deepClip = 1.98f;
    int   qa       = 181;
    int   qb       = 512;
    float swaStart = 0.85f;
    uint64_t seed  = 42;
    bool  exportOnly = false;
};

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
                if (++spins < 2000) _mm_pause();
                else std::this_thread::yield();
            }
        }
    }
};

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
        if (!ptr) { std::cerr << "AlignedBuf alloc failed\n"; std::exit(1); }
        std::memset(ptr, 0, bytes);
    }

    void free() {
        if (ptr) { std::free(ptr); ptr = nullptr; count = 0; }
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

struct DeepHeadGrads {
    // Allocated per thread (tiny: ~270 KB per thread for HL=512!)
    std::vector<float> dW1; // [oBuckets * HL * H1]
    float dB1[MAX_OB][H1] = {};
    float dW2[MAX_OB][H1][H2] = {};
    float dB2[MAX_OB][H2] = {};
    float dW3[MAX_OB][H2] = {};
    float dB3[MAX_OB] = {};
    float dSkipBias[MAX_OB] = {};
    double lossSum = 0.0;

    void init(int ob, int hl) {
        dW1.assign(size_t(ob) * hl * H1, 0.0f);
    }
    void zero() {
        std::fill(dW1.begin(), dW1.end(), 0.0f);
        std::memset(dB1, 0, sizeof(dB1));
        std::memset(dW2, 0, sizeof(dW2));
        std::memset(dB2, 0, sizeof(dB2));
        std::memset(dW3, 0, sizeof(dW3));
        std::memset(dB3, 0, sizeof(dB3));
        std::memset(dSkipBias, 0, sizeof(dSkipBias));
        lossSum = 0.0;
    }
};

struct DeepTrainer {
    Config cfg;
    int nIn = 0;
    int nBlocks = 0;

    // Feature Transformer (block-major: blk -> feat -> 16 floats [u0..u7, v0..v7])
    AlignedBuf<float> ftEff, ftBucketW, ftBucketM, ftBucketV, ftGrad;
    AlignedBuf<float> ftSharedW, ftSharedM, ftSharedV;
    AlignedBuf<float> ftBiasW, ftBiasM, ftBiasV, ftBiasGrad;

    // Direct SCReLU skip weights per block: [nBlocks][oBuckets][2 * BLOCK_W]
    AlignedBuf<float> skipW, skipM, skipV, skipGrad;
    float skipBiasW[MAX_OB] = {}, skipBiasM[MAX_OB] = {}, skipBiasV[MAX_OB] = {};

    // Deep Head weights:
    //   W1: [oBuckets][HL][H1]   (input order: [0..HL/2-1] = STM pairwise, [HL/2..HL-1] = NSTM pairwise)
    //   B1: [oBuckets][H1]
    //   W2: [oBuckets][H1][H2]
    //   B2: [oBuckets][H2]
    //   W3: [oBuckets][H2]
    //   B3: [oBuckets]
    AlignedBuf<float> w1W, w1M, w1V;
    AlignedBuf<float> b1W, b1M, b1V;
    AlignedBuf<float> w2W, w2M, w2V;
    AlignedBuf<float> b2W, b2M, b2V;
    AlignedBuf<float> w3W, w3M, w3V;
    float b3W[MAX_OB] = {}, b3M[MAX_OB] = {}, b3V[MAX_OB] = {};

    // Micro-batch working buffers
    std::vector<DecodedPos> batchDec;
    AlignedBuf<float> accStm;      // [nBlocks * microBatch * BLOCK_W]
    AlignedBuf<float> accNstm;     // [nBlocks * microBatch * BLOCK_W]
    AlignedBuf<float> partialSkip; // [nBlocks * microBatch]
    AlignedBuf<float> pwFeat;      // [microBatch * HL]  (pos-major so L1 reads contiguously!)
    AlignedBuf<float> dPwFeat;     // [microBatch * HL]
    AlignedBuf<float> dOut;        // [microBatch]

    uint64_t adamStep = 0;

    explicit DeepTrainer(const Config& c) : cfg(c) {
        if (cfg.hl % 64 != 0) { std::cerr << "HL must be multiple of 64\n"; std::exit(1); }
        nIn = cfg.kBuckets * 768;
        nBlocks = cfg.hl / BLOCK_W;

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

        size_t skSize = size_t(nBlocks) * cfg.oBuckets * 2 * BLOCK_W;
        skipW.alloc(skSize);
        skipM.alloc(skSize);
        skipV.alloc(skSize);
        skipGrad.alloc(skSize);

        w1W.alloc(size_t(cfg.oBuckets) * cfg.hl * H1);
        w1M.alloc(w1W.count);
        w1V.alloc(w1W.count);
        b1W.alloc(size_t(cfg.oBuckets) * H1);
        b1M.alloc(b1W.count);
        b1V.alloc(b1W.count);

        w2W.alloc(size_t(cfg.oBuckets) * H1 * H2);
        w2M.alloc(w2W.count);
        w2V.alloc(w2W.count);
        b2W.alloc(size_t(cfg.oBuckets) * H2);
        b2M.alloc(b2W.count);
        b2V.alloc(b2W.count);

        w3W.alloc(size_t(cfg.oBuckets) * H2);
        w3M.alloc(w3W.count);
        w3V.alloc(w3W.count);

        batchDec.resize(cfg.batchSize);
        accStm.alloc(size_t(nBlocks) * cfg.microBatch * BLOCK_W);
        accNstm.alloc(size_t(nBlocks) * cfg.microBatch * BLOCK_W);
        partialSkip.alloc(size_t(nBlocks) * cfg.microBatch);
        pwFeat.alloc(size_t(cfg.microBatch) * cfg.hl);
        dPwFeat.alloc(size_t(cfg.microBatch) * cfg.hl);
        dOut.alloc(size_t(cfg.microBatch));

        initWeights();
    }

    void initWeights() {
        std::mt19937_64 rng(cfg.seed);
        std::normal_distribution<float> ftDist(0.0f, 0.04f);
        std::normal_distribution<float> skDist(0.0f, 1.0f / std::sqrt(float(2 * cfg.hl)));
        std::normal_distribution<float> w1Dist(0.0f, 1.0f / std::sqrt(float(cfg.hl)));
        std::normal_distribution<float> w2Dist(0.0f, 1.0f / std::sqrt(float(H1)));
        std::normal_distribution<float> w3Dist(0.0f, 0.5f / std::sqrt(float(H2)));

        if (cfg.factorized) {
            for (size_t i = 0; i < ftSharedW.count; ++i) ftSharedW[i] = ftDist(rng);
            std::memset(ftBucketW.ptr, 0, ftBucketW.count * sizeof(float));
        } else {
            for (size_t i = 0; i < ftBucketW.count; ++i) ftBucketW[i] = ftDist(rng);
        }
        for (size_t i = 0; i < ftBiasW.count; ++i) ftBiasW[i] = 0.05f;
        for (size_t i = 0; i < skipW.count; ++i) skipW[i] = skDist(rng);
        for (size_t i = 0; i < w1W.count; ++i) w1W[i] = w1Dist(rng);
        for (size_t i = 0; i < b1W.count; ++i) b1W[i] = 0.1f;
        for (size_t i = 0; i < w2W.count; ++i) w2W[i] = w2Dist(rng);
        for (size_t i = 0; i < b2W.count; ++i) b2W[i] = 0.1f;
        for (size_t i = 0; i < w3W.count; ++i) w3W[i] = w3Dist(rng);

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
                _mm256_store_ps(dst + i, _mm256_add_ps(_mm256_load_ps(shBlk + i), _mm256_load_ps(srcB + i)));
            }
        }
    }

    void coalesceAllBlocks() {
        for (int blk = 0; blk < nBlocks; ++blk) coalesceBlock(blk);
    }

    // Phase 1: FT forward + SCReLU skip partial dot + populate Pairwise features pwFeat[i]
    inline void forwardBlock(int blk, int mbOffset, int mbCount) {
        const float* effBlk = ftEff.ptr + size_t(blk) * nIn * BLOCK_W;
        const float* bias   = ftBiasW.ptr + size_t(blk) * BLOCK_W;
        const float* skBlk  = skipW.ptr + size_t(blk) * cfg.oBuckets * 2 * BLOCK_W;
        float* aStmBlk      = accStm.ptr  + size_t(blk) * cfg.microBatch * BLOCK_W;
        float* aNstmBlk     = accNstm.ptr + size_t(blk) * cfg.microBatch * BLOCK_W;
        float* pSkipBlk     = partialSkip.ptr + size_t(blk) * cfg.microBatch;

        const __m256 b0 = _mm256_load_ps(bias + 0);
        const __m256 b1 = _mm256_load_ps(bias + 8);
        const __m256 zero = _mm256_setzero_ps();
        const __m256 one  = _mm256_set1_ps(1.0f);
        const int P = cfg.hl / 2;
        const int pwOffS = blk * PW_BLK;
        const int pwOffN = P + blk * PW_BLK;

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

            // Store pairwise features u*v for deep L1 head (disjoint indices per block!)
            float* pwRow = pwFeat.ptr + size_t(i) * cfg.hl;
            _mm256_store_ps(pwRow + pwOffS, _mm256_mul_ps(s0, s1));
            _mm256_store_ps(pwRow + pwOffN, _mm256_mul_ps(n0, n1));

            // Direct SCReLU skip dot product
            const float* wS = skBlk + size_t(dp.oBucket) * 2 * BLOCK_W;
            const float* wN = wS + BLOCK_W;
            __m256 dot = _mm256_mul_ps(_mm256_mul_ps(s0, s0), _mm256_load_ps(wS + 0));
            dot = _mm256_fmadd_ps(_mm256_mul_ps(s1, s1), _mm256_load_ps(wS + 8), dot);
            dot = _mm256_fmadd_ps(_mm256_mul_ps(n0, n0), _mm256_load_ps(wN + 0), dot);
            dot = _mm256_fmadd_ps(_mm256_mul_ps(n1, n1), _mm256_load_ps(wN + 8), dot);

            __m128 hi = _mm256_extractf128_ps(dot, 1);
            __m128 lo = _mm256_castps256_ps128(dot);
            __m128 sum4 = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(sum4);
            __m128 sum2 = _mm_add_ps(sum4, shuf);
            shuf = _mm_movehl_ps(shuf, sum2);
            pSkipBlk[i] = _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
        }
    }

    // Phase 2: Deep head forward + loss + deep head backward (parallel across positions!)
    inline void deepForwardBackwardRange(int mbOffset, int lo, int hi, DeepHeadGrads& g) {
        const float invB = 1.0f / float(cfg.batchSize);
        const bool isPow2 = (cfg.lossPow == 2.0f);
        const int HL = cfg.hl;
        const __m256 zero = _mm256_setzero_ps();
        const __m256 one  = _mm256_set1_ps(1.0f);
        const __m256 two  = _mm256_set1_ps(2.0f);

        for (int i = lo; i < hi; ++i) {
            const DecodedPos& dp = batchDec[mbOffset + i];
            const int ob = dp.oBucket;

            // 1. Sum direct SCReLU skip output
            float skipOut = skipBiasW[ob];
            for (int blk = 0; blk < nBlocks; ++blk) {
                skipOut += partialSkip[size_t(blk) * cfg.microBatch + i];
            }

            // 2. L1 forward: pwFeat[i][0..HL-1] -> z1[0..15] with zero-skipping!
            const float* pwRow = pwFeat.ptr + size_t(i) * HL;
            const float* w1Ob  = w1W.ptr + size_t(ob) * HL * H1;
            const float* b1Ob  = b1W.ptr + size_t(ob) * H1;
            __m256 z1_0 = _mm256_load_ps(b1Ob + 0);
            __m256 z1_1 = _mm256_load_ps(b1Ob + 8);

            for (int p = 0; p < HL; ++p) {
                float xp = pwRow[p];
                if (xp == 0.0f) continue;
                __m256 vx = _mm256_set1_ps(xp);
                const float* wr = w1Ob + size_t(p) * H1;
                z1_0 = _mm256_fmadd_ps(vx, _mm256_load_ps(wr + 0), z1_0);
                z1_1 = _mm256_fmadd_ps(vx, _mm256_load_ps(wr + 8), z1_1);
            }

            // SCReLU on L1 -> a1[0..15]
            __m256 c1_0 = _mm256_min_ps(_mm256_max_ps(z1_0, zero), one);
            __m256 c1_1 = _mm256_min_ps(_mm256_max_ps(z1_1, zero), one);
            __m256 a1_0 = _mm256_mul_ps(c1_0, c1_0);
            __m256 a1_1 = _mm256_mul_ps(c1_1, c1_1);
            alignas(32) float a1Arr[H1];
            _mm256_store_ps(a1Arr + 0, a1_0);
            _mm256_store_ps(a1Arr + 8, a1_1);

            // 3. L2 forward: a1[0..15] -> z2[0..31]
            const float* w2Ob = w2W.ptr + size_t(ob) * H1 * H2;
            const float* b2Ob = b2W.ptr + size_t(ob) * H2;
            __m256 z2_0 = _mm256_load_ps(b2Ob + 0);
            __m256 z2_1 = _mm256_load_ps(b2Ob + 8);
            __m256 z2_2 = _mm256_load_ps(b2Ob + 16);
            __m256 z2_3 = _mm256_load_ps(b2Ob + 24);
            for (int j = 0; j < H1; ++j) {
                float aj = a1Arr[j];
                if (aj == 0.0f) continue;
                __m256 va = _mm256_set1_ps(aj);
                const float* wr = w2Ob + size_t(j) * H2;
                z2_0 = _mm256_fmadd_ps(va, _mm256_load_ps(wr + 0),  z2_0);
                z2_1 = _mm256_fmadd_ps(va, _mm256_load_ps(wr + 8),  z2_1);
                z2_2 = _mm256_fmadd_ps(va, _mm256_load_ps(wr + 16), z2_2);
                z2_3 = _mm256_fmadd_ps(va, _mm256_load_ps(wr + 24), z2_3);
            }

            // SCReLU on L2 -> a2[0..31]
            __m256 c2_0 = _mm256_min_ps(_mm256_max_ps(z2_0, zero), one);
            __m256 c2_1 = _mm256_min_ps(_mm256_max_ps(z2_1, zero), one);
            __m256 c2_2 = _mm256_min_ps(_mm256_max_ps(z2_2, zero), one);
            __m256 c2_3 = _mm256_min_ps(_mm256_max_ps(z2_3, zero), one);
            __m256 a2_0 = _mm256_mul_ps(c2_0, c2_0);
            __m256 a2_1 = _mm256_mul_ps(c2_1, c2_1);
            __m256 a2_2 = _mm256_mul_ps(c2_2, c2_2);
            __m256 a2_3 = _mm256_mul_ps(c2_3, c2_3);

            // 4. L3 forward: a2[0..31] -> scalar
            const float* w3Ob = w3W.ptr + size_t(ob) * H2;
            __m256 w3_0 = _mm256_load_ps(w3Ob + 0);
            __m256 w3_1 = _mm256_load_ps(w3Ob + 8);
            __m256 w3_2 = _mm256_load_ps(w3Ob + 16);
            __m256 w3_3 = _mm256_load_ps(w3Ob + 24);
            __m256 d3 = _mm256_mul_ps(a2_0, w3_0);
            d3 = _mm256_fmadd_ps(a2_1, w3_1, d3);
            d3 = _mm256_fmadd_ps(a2_2, w3_2, d3);
            d3 = _mm256_fmadd_ps(a2_3, w3_3, d3);
            __m128 hi4 = _mm256_extractf128_ps(d3, 1);
            __m128 lo4 = _mm256_castps256_ps128(d3);
            __m128 s4  = _mm_add_ps(lo4, hi4);
            __m128 sh  = _mm_movehdup_ps(s4);
            __m128 s2  = _mm_add_ps(s4, sh);
            sh = _mm_movehl_ps(sh, s2);
            float deepOut = b3W[ob] + _mm_cvtss_f32(_mm_add_ss(s2, sh));

            // 5. Total output & loss
            float z = skipOut + deepOut;
            float pred = fastSigmoid(z);
            float diff = pred - dp.target;
            float dLdp;
            if (isPow2) {
                g.lossSum += double(diff * diff);
                dLdp = 2.0f * diff;
            } else {
                float ad = std::abs(diff);
                g.lossSum += std::pow(double(ad), double(cfg.lossPow));
                dLdp = cfg.lossPow * std::copysign(std::pow(ad, cfg.lossPow - 1.0f), diff);
            }
            float dout = dLdp * pred * (1.0f - pred) * invB;
            dOut[i] = dout;
            g.dSkipBias[ob] += dout;
            g.dB3[ob] += dout;

            // 6. L3 backward -> dZ2[0..31]
            __m256 vd = _mm256_set1_ps(dout);
            __m256 vd2 = _mm256_mul_ps(vd, two);
            float* dw3Ob = g.dW3[ob];
            _mm256_storeu_ps(dw3Ob + 0,  _mm256_fmadd_ps(vd, a2_0, _mm256_loadu_ps(dw3Ob + 0)));
            _mm256_storeu_ps(dw3Ob + 8,  _mm256_fmadd_ps(vd, a2_1, _mm256_loadu_ps(dw3Ob + 8)));
            _mm256_storeu_ps(dw3Ob + 16, _mm256_fmadd_ps(vd, a2_2, _mm256_loadu_ps(dw3Ob + 16)));
            _mm256_storeu_ps(dw3Ob + 24, _mm256_fmadd_ps(vd, a2_3, _mm256_loadu_ps(dw3Ob + 24)));

            auto screluDeriv = [&](__m256 zRaw, __m256 c, __m256 gradA) -> __m256 {
                __m256 m = _mm256_and_ps(_mm256_cmp_ps(zRaw, zero, _CMP_GT_OQ),
                                         _mm256_cmp_ps(zRaw, one,  _CMP_LT_OQ));
                return _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(two, c), gradA), m);
            };

            __m256 dz2_0 = screluDeriv(z2_0, c2_0, _mm256_mul_ps(vd, w3_0));
            __m256 dz2_1 = screluDeriv(z2_1, c2_1, _mm256_mul_ps(vd, w3_1));
            __m256 dz2_2 = screluDeriv(z2_2, c2_2, _mm256_mul_ps(vd, w3_2));
            __m256 dz2_3 = screluDeriv(z2_3, c2_3, _mm256_mul_ps(vd, w3_3));
            (void)vd2;

            float* db2Ob = g.dB2[ob];
            _mm256_storeu_ps(db2Ob + 0,  _mm256_add_ps(_mm256_loadu_ps(db2Ob + 0),  dz2_0));
            _mm256_storeu_ps(db2Ob + 8,  _mm256_add_ps(_mm256_loadu_ps(db2Ob + 8),  dz2_1));
            _mm256_storeu_ps(db2Ob + 16, _mm256_add_ps(_mm256_loadu_ps(db2Ob + 16), dz2_2));
            _mm256_storeu_ps(db2Ob + 24, _mm256_add_ps(_mm256_loadu_ps(db2Ob + 24), dz2_3));

            // 7. L2 backward -> dA1[0..15] -> dZ1[0..15]
            alignas(32) float da1Arr[H1];
            for (int j = 0; j < H1; ++j) {
                const float* wr = w2Ob + size_t(j) * H2;
                float aj = a1Arr[j];
                if (aj != 0.0f) {
                    __m256 vaj = _mm256_set1_ps(aj);
                    float* dwr = g.dW2[ob][j];
                    _mm256_storeu_ps(dwr + 0,  _mm256_fmadd_ps(vaj, dz2_0, _mm256_loadu_ps(dwr + 0)));
                    _mm256_storeu_ps(dwr + 8,  _mm256_fmadd_ps(vaj, dz2_1, _mm256_loadu_ps(dwr + 8)));
                    _mm256_storeu_ps(dwr + 16, _mm256_fmadd_ps(vaj, dz2_2, _mm256_loadu_ps(dwr + 16)));
                    _mm256_storeu_ps(dwr + 24, _mm256_fmadd_ps(vaj, dz2_3, _mm256_loadu_ps(dwr + 24)));
                }
                __m256 acc = _mm256_mul_ps(dz2_0, _mm256_load_ps(wr + 0));
                acc = _mm256_fmadd_ps(dz2_1, _mm256_load_ps(wr + 8),  acc);
                acc = _mm256_fmadd_ps(dz2_2, _mm256_load_ps(wr + 16), acc);
                acc = _mm256_fmadd_ps(dz2_3, _mm256_load_ps(wr + 24), acc);
                __m128 h4 = _mm256_extractf128_ps(acc, 1);
                __m128 l4 = _mm256_castps256_ps128(acc);
                __m128 t4 = _mm_add_ps(l4, h4);
                __m128 tsh = _mm_movehdup_ps(t4);
                __m128 t2 = _mm_add_ps(t4, tsh);
                tsh = _mm_movehl_ps(tsh, t2);
                da1Arr[j] = _mm_cvtss_f32(_mm_add_ss(t2, tsh));
            }

            __m256 dz1_0 = screluDeriv(z1_0, c1_0, _mm256_load_ps(da1Arr + 0));
            __m256 dz1_1 = screluDeriv(z1_1, c1_1, _mm256_load_ps(da1Arr + 8));
            float* db1Ob = g.dB1[ob];
            _mm256_storeu_ps(db1Ob + 0, _mm256_add_ps(_mm256_loadu_ps(db1Ob + 0), dz1_0));
            _mm256_storeu_ps(db1Ob + 8, _mm256_add_ps(_mm256_loadu_ps(db1Ob + 8), dz1_1));

            // 8. L1 backward -> dW1 & dPwFeat[i][0..HL-1]
            // Note: we only need dPwFeat[i][p] when pwRow[p] != 0 (wait: even if pwRow[p]==0 because u==0 and v>0,
            // du = dPw * v could be non-zero? NO! u==0 has mask mu=(u>0 && u<1)==0!
            // If u>0 and v>0 then pwRow[p] = u*v > 0! If u<=0 or v<=0 then BOTH:
            //   - if u<=0 and v>0: mu=0 (so du=0), and dv = dPw * u = 0!
            //   - if u>0 and v<=0: mv=0 (so dv=0), and du = dPw * v = 0!
            // THEREFORE WHEN pwRow[p] == 0.0f, BOTH du AND dv ARE MATHEMATICALLY GUARANTEED TO BE EXACTLY 0.0f!!
            // ZERO-SKIPPING L1 BACKWARD IS 100% MATHEMATICALLY EXACT!!)
            float* dPwRow = dPwFeat.ptr + size_t(i) * HL;
            float* dw1Ob  = g.dW1.data() + size_t(ob) * HL * H1;
            for (int p = 0; p < HL; ++p) {
                float xp = pwRow[p];
                if (xp == 0.0f) {
                    dPwRow[p] = 0.0f;
                    continue;
                }
                __m256 vx = _mm256_set1_ps(xp);
                const float* wr = w1Ob + size_t(p) * H1;
                float* dwr = dw1Ob + size_t(p) * H1;
                _mm256_storeu_ps(dwr + 0, _mm256_fmadd_ps(vx, dz1_0, _mm256_loadu_ps(dwr + 0)));
                _mm256_storeu_ps(dwr + 8, _mm256_fmadd_ps(vx, dz1_1, _mm256_loadu_ps(dwr + 8)));

                __m256 acc = _mm256_mul_ps(dz1_0, _mm256_load_ps(wr + 0));
                acc = _mm256_fmadd_ps(dz1_1, _mm256_load_ps(wr + 8), acc);
                __m128 h4 = _mm256_extractf128_ps(acc, 1);
                __m128 l4 = _mm256_castps256_ps128(acc);
                __m128 t4 = _mm_add_ps(l4, h4);
                __m128 tsh = _mm_movehdup_ps(t4);
                __m128 t2 = _mm_add_ps(t4, tsh);
                tsh = _mm_movehl_ps(tsh, t2);
                dPwRow[p] = _mm_cvtss_f32(_mm_add_ss(t2, tsh));
            }
        }
    }

    // Phase 3: Combine SCReLU skip grad + Pairwise deep grad -> scatter into FT_grad[blk]
    inline void backwardBlock(int blk, int mbOffset, int mbCount) {
        float* gradBlk     = ftGrad.ptr + size_t(blk) * nIn * BLOCK_W;
        float* biasGradBlk = ftBiasGrad.ptr + size_t(blk) * BLOCK_W;
        const float* skBlk = skipW.ptr + size_t(blk) * cfg.oBuckets * 2 * BLOCK_W;
        float* skGradBlk   = skipGrad.ptr + size_t(blk) * cfg.oBuckets * 2 * BLOCK_W;
        const float* aStmBlk  = accStm.ptr  + size_t(blk) * cfg.microBatch * BLOCK_W;
        const float* aNstmBlk = accNstm.ptr + size_t(blk) * cfg.microBatch * BLOCK_W;

        const __m256 zero = _mm256_setzero_ps();
        const __m256 one  = _mm256_set1_ps(1.0f);
        const __m256 two  = _mm256_set1_ps(2.0f);
        const int P = cfg.hl / 2;
        const int pwOffS = blk * PW_BLK;
        const int pwOffN = P + blk * PW_BLK;

        __m256 bg0 = _mm256_load_ps(biasGradBlk + 0);
        __m256 bg1 = _mm256_load_ps(biasGradBlk + 8);

        for (int i = 0; i < mbCount; ++i) {
            const float dout = dOut[i];
            if (dout == 0.0f) continue;

            const DecodedPos& dp = batchDec[mbOffset + i];
            const int np = dp.nPieces;
            const __m256 vd = _mm256_set1_ps(dout);
            const __m256 vd2 = _mm256_mul_ps(vd, two);

            const float* srcS = aStmBlk  + size_t(i) * BLOCK_W;
            const float* srcN = aNstmBlk + size_t(i) * BLOCK_W;
            const __m256 s0 = _mm256_load_ps(srcS + 0);
            const __m256 s1 = _mm256_load_ps(srcS + 8);
            const __m256 n0 = _mm256_load_ps(srcN + 0);
            const __m256 n1 = _mm256_load_ps(srcN + 8);

            const float* wS = skBlk + size_t(dp.oBucket) * 2 * BLOCK_W;
            const float* wN = wS + BLOCK_W;
            float* gS = skGradBlk + size_t(dp.oBucket) * 2 * BLOCK_W;
            float* gN = gS + BLOCK_W;

            const float* dPwRow = dPwFeat.ptr + size_t(i) * cfg.hl;
            const __m256 dpwS = _mm256_load_ps(dPwRow + pwOffS);
            const __m256 dpwN = _mm256_load_ps(dPwRow + pwOffN);

            auto combGrad = [&](const __m256& xu, const __m256& xv,
                                const float* wu, const float* wv,
                                float* gu, float* gv,
                                const __m256& dpw,
                                __m256& duOut, __m256& dvOut) {
                __m256 cu = _mm256_min_ps(_mm256_max_ps(xu, zero), one);
                __m256 cv = _mm256_min_ps(_mm256_max_ps(xv, zero), one);
                // SCReLU skip weight gradients
                _mm256_store_ps(gu, _mm256_fmadd_ps(vd, _mm256_mul_ps(cu, cu), _mm256_load_ps(gu)));
                _mm256_store_ps(gv, _mm256_fmadd_ps(vd, _mm256_mul_ps(cv, cv), _mm256_load_ps(gv)));
                // Combined gradient wrt clamped cu, cv: (2 * dout * w_skip * c) + (dPw * c_other)
                __m256 gcu = _mm256_fmadd_ps(dpw, cv, _mm256_mul_ps(_mm256_mul_ps(vd2, cu), _mm256_load_ps(wu)));
                __m256 gcv = _mm256_fmadd_ps(dpw, cu, _mm256_mul_ps(_mm256_mul_ps(vd2, cv), _mm256_load_ps(wv)));
                __m256 mu = _mm256_and_ps(_mm256_cmp_ps(xu, zero, _CMP_GT_OQ), _mm256_cmp_ps(xu, one, _CMP_LT_OQ));
                __m256 mv = _mm256_and_ps(_mm256_cmp_ps(xv, zero, _CMP_GT_OQ), _mm256_cmp_ps(xv, one, _CMP_LT_OQ));
                duOut = _mm256_and_ps(gcu, mu);
                dvOut = _mm256_and_ps(gcv, mv);
            };

            __m256 ds0, ds1, dn0, dn1;
            combGrad(s0, s1, wS + 0, wS + 8, gS + 0, gS + 8, dpwS, ds0, ds1);
            combGrad(n0, n1, wN + 0, wN + 8, gN + 0, gN + 8, dpwN, dn0, dn1);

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

    inline void adamStepBlock(int blk, float lr, float bc1, float bc2) {
        constexpr float BETA1 = 0.9f, BETA2 = 0.999f, EPS = 1e-8f;
        const __m256 vB1 = _mm256_set1_ps(BETA1), v1B1 = _mm256_set1_ps(1.0f - BETA1);
        const __m256 vB2 = _mm256_set1_ps(BETA2), v1B2 = _mm256_set1_ps(1.0f - BETA2);
        const __m256 vStep = _mm256_set1_ps(lr / bc1), vInvBc2 = _mm256_set1_ps(1.0f / bc2);
        const __m256 vEps = _mm256_set1_ps(EPS), vZero = _mm256_setzero_ps();

        auto adamVec = [&](float* w, float* m, float* v, float* g, size_t len, float wd, float clip) {
            const __m256 vDecay = _mm256_set1_ps(1.0f - lr * wd);
            const __m256 vMinC = _mm256_set1_ps(-clip), vMaxC = _mm256_set1_ps(clip);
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
            float* shW = ftSharedW.ptr + size_t(blk) * 768 * BLOCK_W;
            float* shM = ftSharedM.ptr + size_t(blk) * 768 * BLOCK_W;
            float* shV = ftSharedV.ptr + size_t(blk) * 768 * BLOCK_W;
            const float* gBase = ftGrad.ptr + ftOff;
            const __m256 vMinC = _mm256_set1_ps(-cfg.ftClip), vMaxC = _mm256_set1_ps(cfg.ftClip);
            for (int i = 0; i < 768 * BLOCK_W; i += 8) {
                __m256 vg = _mm256_load_ps(gBase + i);
                for (int kb = 1; kb < cfg.kBuckets; ++kb)
                    vg = _mm256_add_ps(vg, _mm256_load_ps(gBase + size_t(kb) * 768 * BLOCK_W + i));
                __m256 vm = _mm256_fmadd_ps(vB1, _mm256_load_ps(shM + i), _mm256_mul_ps(v1B1, vg));
                __m256 vv = _mm256_fmadd_ps(vB2, _mm256_load_ps(shV + i), _mm256_mul_ps(v1B2, _mm256_mul_ps(vg, vg)));
                _mm256_store_ps(shM + i, vm);
                _mm256_store_ps(shV + i, vv);
                __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vv, vInvBc2)), vEps);
                __m256 vw = _mm256_sub_ps(_mm256_load_ps(shW + i), _mm256_div_ps(_mm256_mul_ps(vStep, vm), denom));
                _mm256_store_ps(shW + i, _mm256_min_ps(_mm256_max_ps(vw, vMinC), vMaxC));
            }
            adamVec(ftBucketW.ptr + ftOff, ftBucketM.ptr + ftOff, ftBucketV.ptr + ftOff,
                    ftGrad.ptr + ftOff, ftLen, cfg.ftBucketWd, cfg.ftClip);
            float* effBlk = ftEff.ptr + ftOff;
            const float* bktBlk = ftBucketW.ptr + ftOff;
            for (int kb = 0; kb < cfg.kBuckets; ++kb) {
                float* dst = effBlk + size_t(kb) * 768 * BLOCK_W;
                const float* srcB = bktBlk + size_t(kb) * 768 * BLOCK_W;
                for (int i = 0; i < 768 * BLOCK_W; i += 8) {
                    __m256 vs = _mm256_add_ps(_mm256_load_ps(shW + i), _mm256_load_ps(srcB + i));
                    _mm256_store_ps(dst + i, _mm256_min_ps(_mm256_max_ps(vs, vMinC), vMaxC));
                }
            }
        } else {
            adamVec(ftBucketW.ptr + ftOff, ftBucketM.ptr + ftOff, ftBucketV.ptr + ftOff,
                    ftGrad.ptr + ftOff, ftLen, cfg.ftBucketWd, cfg.ftClip);
            std::memcpy(ftEff.ptr + ftOff, ftBucketW.ptr + ftOff, ftLen * sizeof(float));
        }

        size_t bOff = size_t(blk) * BLOCK_W;
        adamVec(ftBiasW.ptr + bOff, ftBiasM.ptr + bOff, ftBiasV.ptr + bOff,
                ftBiasGrad.ptr + bOff, BLOCK_W, 0.0f, cfg.ftClip);

        size_t skLen = size_t(cfg.oBuckets) * 2 * BLOCK_W;
        size_t skOff = size_t(blk) * skLen;
        adamVec(skipW.ptr + skOff, skipM.ptr + skOff, skipV.ptr + skOff,
                skipGrad.ptr + skOff, skLen, 0.0f, cfg.l1Clip);
    }

    void adamStepDeepHead(const std::vector<DeepHeadGrads>& tGrads, float lr, float bc1, float bc2) {
        constexpr float BETA1 = 0.9f, BETA2 = 0.999f, EPS = 1e-8f;
        auto stepScalar = [&](float& w, float& m, float& v, float g, float wd, float clip) {
            m = BETA1 * m + (1.0f - BETA1) * g;
            v = BETA2 * v + (1.0f - BETA2) * g * g;
            w = w * (1.0f - lr * wd) - lr * (m / bc1) / (std::sqrt(v / bc2) + EPS);
            w = std::clamp(w, -clip, clip);
        };

        const int T = int(tGrads.size());
        for (size_t i = 0; i < w1W.count; ++i) {
            float g = 0.0f;
            for (int t = 0; t < T; ++t) g += tGrads[t].dW1[i];
            stepScalar(w1W[i], w1M[i], w1V[i], g, cfg.deepWd, cfg.deepClip);
        }
        for (int ob = 0; ob < cfg.oBuckets; ++ob) {
            for (int j = 0; j < H1; ++j) {
                float g = 0.0f;
                for (int t = 0; t < T; ++t) g += tGrads[t].dB1[ob][j];
                stepScalar(b1W[ob * H1 + j], b1M[ob * H1 + j], b1V[ob * H1 + j], g, 0.0f, 8.0f);
                for (int k = 0; k < H2; ++k) {
                    float gw = 0.0f;
                    for (int t = 0; t < T; ++t) gw += tGrads[t].dW2[ob][j][k];
                    size_t idx = (size_t(ob) * H1 + j) * H2 + k;
                    stepScalar(w2W[idx], w2M[idx], w2V[idx], gw, cfg.deepWd, cfg.deepClip);
                }
            }
            for (int k = 0; k < H2; ++k) {
                float gb = 0.0f, gw = 0.0f;
                for (int t = 0; t < T; ++t) { gb += tGrads[t].dB2[ob][k]; gw += tGrads[t].dW3[ob][k]; }
                stepScalar(b2W[ob * H2 + k], b2M[ob * H2 + k], b2V[ob * H2 + k], gb, 0.0f, 8.0f);
                stepScalar(w3W[ob * H2 + k], w3M[ob * H2 + k], w3V[ob * H2 + k], gw, cfg.deepWd, 8.0f);
            }
            float gb3 = 0.0f, gsb = 0.0f;
            for (int t = 0; t < T; ++t) { gb3 += tGrads[t].dB3[ob]; gsb += tGrads[t].dSkipBias[ob]; }
            stepScalar(b3W[ob], b3M[ob], b3V[ob], gb3, 0.0f, 8.0f);
            stepScalar(skipBiasW[ob], skipBiasM[ob], skipBiasV[ob], gsb, 0.0f, 8.0f);
        }
    }

    struct QuantExport {
        std::vector<int16_t> qFtW;   // [nIn * HL]  (unpacked pairwise layout: [u_0..P-1, v_0..P-1]!)
        std::vector<int16_t> qFtB;   // [HL]
        std::vector<int16_t> qSkipW; // [oBuckets * 2 * HL] (unpacked to match qFtW layout!)
        std::vector<int32_t> qSkipB; // [oBuckets] (scaled by QA * QB)
        // Deep head weights (packed for AVX2 maddubs: W1 [oBuckets][HL/4][H1][4] int8!)
        std::vector<int8_t>  qW1;    // [oBuckets * HL * H1]
        std::vector<int32_t> qB1;    // [oBuckets * H1]  (scaled by 128 * 64)
        std::vector<int8_t>  qW2;    // [oBuckets * H1 * H2] (packed [oBuckets][H1/4][H2][4] int8!)
        std::vector<int32_t> qB2;    // [oBuckets * H2]  (scaled by 128 * 64)
        std::vector<int16_t> qW3;    // [oBuckets * H2]  (scaled by 512)
        std::vector<int32_t> qB3;    // [oBuckets]       (scaled by 128 * 512)
    };

    QuantExport quantizeAndExport(const std::string& path, bool skipCoalesce = false) {
        if (!skipCoalesce) coalesceAllBlocks();
        const int QA = cfg.qa;
        const int QB = cfg.qb;
        const int HL = cfg.hl;
        const int P  = HL / 2;
        const int OB = cfg.oBuckets;

        auto q16 = [](float x, double q) -> int16_t {
            return int16_t(std::clamp<long>(std::lround(double(x) * q), -32767, 32767));
        };
        auto q8 = [](float x, double q) -> int8_t {
            return int8_t(std::clamp<long>(std::lround(double(x) * q), -127, 127));
        };

        QuantExport qe;
        qe.qFtW.resize(size_t(nIn) * HL);
        qe.qFtB.resize(HL);
        qe.qSkipW.resize(size_t(OB) * 2 * HL);
        qe.qSkipB.resize(OB);
        qe.qW1.resize(size_t(OB) * HL * H1);
        qe.qB1.resize(size_t(OB) * H1);
        qe.qW2.resize(size_t(OB) * H1 * H2);
        qe.qB2.resize(size_t(OB) * H2);
        qe.qW3.resize(size_t(OB) * H2);
        qe.qB3.resize(OB);

        // Unpack FT and skipW so accumulator layout is [u_0..P-1, v_0..P-1] for contiguous Pairwise AVX2!
        for (int blk = 0; blk < nBlocks; ++blk) {
            const float* effBlk = ftEff.ptr + size_t(blk) * nIn * BLOCK_W;
            for (int f = 0; f < nIn; ++f) {
                const float* src = effBlk + size_t(f) * BLOCK_W;
                int16_t* dstU = &qe.qFtW[size_t(f) * HL + blk * PW_BLK];
                int16_t* dstV = &qe.qFtW[size_t(f) * HL + P + blk * PW_BLK];
                for (int j = 0; j < PW_BLK; ++j) {
                    dstU[j] = q16(src[j],          double(QA));
                    dstV[j] = q16(src[PW_BLK + j], double(QA));
                }
            }
            const float* bSrc = ftBiasW.ptr + size_t(blk) * BLOCK_W;
            for (int j = 0; j < PW_BLK; ++j) {
                qe.qFtB[blk * PW_BLK + j]     = q16(bSrc[j],          double(QA));
                qe.qFtB[P + blk * PW_BLK + j] = q16(bSrc[PW_BLK + j], double(QA));
            }
            const float* skBlk = skipW.ptr + size_t(blk) * OB * 2 * BLOCK_W;
            for (int ob = 0; ob < OB; ++ob) {
                const float* wS = skBlk + size_t(ob) * 2 * BLOCK_W;
                const float* wN = wS + BLOCK_W;
                int16_t* dS = &qe.qSkipW[size_t(ob) * 2 * HL];
                int16_t* dN = dS + HL;
                for (int j = 0; j < PW_BLK; ++j) {
                    dS[blk * PW_BLK + j]     = q16(wS[j],          double(QB));
                    dS[P + blk * PW_BLK + j] = q16(wS[PW_BLK + j], double(QB));
                    dN[blk * PW_BLK + j]     = q16(wN[j],          double(QB));
                    dN[P + blk * PW_BLK + j] = q16(wN[PW_BLK + j], double(QB));
                }
            }
        }

        for (int ob = 0; ob < OB; ++ob) {
            qe.qSkipB[ob] = int32_t(std::lround(double(skipBiasW[ob]) * double(QA) * double(QB)));
            // Pack W1 as [HL/4][H1][4] for fast AVX2 maddubs!
            const float* w1Ob = w1W.ptr + size_t(ob) * HL * H1;
            int8_t* dstW1 = &qe.qW1[size_t(ob) * HL * H1];
            for (int p4 = 0; p4 < HL / 4; ++p4) {
                for (int j = 0; j < H1; ++j) {
                    for (int r = 0; r < 4; ++r) {
                        dstW1[(p4 * H1 + j) * 4 + r] = q8(w1Ob[(p4 * 4 + r) * H1 + j], 64.0);
                    }
                }
            }
            for (int j = 0; j < H1; ++j) {
                qe.qB1[ob * H1 + j] = int32_t(std::lround(double(b1W[ob * H1 + j]) * 128.0 * 64.0));
            }
            // Pack W2 as [H1/4][H2][4] for fast AVX2 maddubs!
            const float* w2Ob = w2W.ptr + size_t(ob) * H1 * H2;
            int8_t* dstW2 = &qe.qW2[size_t(ob) * H1 * H2];
            for (int j4 = 0; j4 < H1 / 4; ++j4) {
                for (int k = 0; k < H2; ++k) {
                    for (int r = 0; r < 4; ++r) {
                        dstW2[(j4 * H2 + k) * 4 + r] = q8(w2Ob[(j4 * 4 + r) * H2 + k], 64.0);
                    }
                }
            }
            for (int k = 0; k < H2; ++k) {
                qe.qB2[ob * H2 + k] = int32_t(std::lround(double(b2W[ob * H2 + k]) * 128.0 * 64.0));
                qe.qW3[ob * H2 + k] = q16(w3W[ob * H2 + k], 512.0);
            }
            qe.qB3[ob] = int32_t(std::lround(double(b3W[ob]) * 128.0 * 512.0));
        }

        if (!path.empty()) {
            NNUEFormat::Header hdr{};
            hdr.magic    = NNUEFormat::MAGIC;
            hdr.version  = 2; // Deep Residual NNUE
            hdr.kBuckets = uint32_t(cfg.kBuckets);
            hdr.hl       = uint32_t(cfg.hl);
            hdr.oBuckets = uint32_t(cfg.oBuckets);
            hdr.actMode  = 2; // SCReLU_skip + Pairwise->16->32->1
            hdr.qa       = QA;
            hdr.qb       = QB;
            hdr.scale    = int32_t(std::lround(cfg.evalScale));
            hdr.reserved[0] = H1;
            hdr.reserved[1] = H2;

            std::ofstream out(path, std::ios::binary);
            if (!out) { std::cerr << "Cannot write " << path << "\n"; std::exit(1); }
            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(qe.qFtW.data()), qe.qFtW.size() * sizeof(int16_t));
            out.write(reinterpret_cast<const char*>(qe.qFtB.data()), qe.qFtB.size() * sizeof(int16_t));
            out.write(reinterpret_cast<const char*>(qe.qSkipW.data()), qe.qSkipW.size() * sizeof(int16_t));
            out.write(reinterpret_cast<const char*>(qe.qSkipB.data()), qe.qSkipB.size() * sizeof(int32_t));
            out.write(reinterpret_cast<const char*>(qe.qW1.data()), qe.qW1.size() * sizeof(int8_t));
            out.write(reinterpret_cast<const char*>(qe.qB1.data()), qe.qB1.size() * sizeof(int32_t));
            out.write(reinterpret_cast<const char*>(qe.qW2.data()), qe.qW2.size() * sizeof(int8_t));
            out.write(reinterpret_cast<const char*>(qe.qB2.data()), qe.qB2.size() * sizeof(int32_t));
            out.write(reinterpret_cast<const char*>(qe.qW3.data()), qe.qW3.size() * sizeof(int16_t));
            out.write(reinterpret_cast<const char*>(qe.qB3.data()), qe.qB3.size() * sizeof(int32_t));
            out.close();
        }
        return qe;
    }

    struct ValMetrics {
        double lossObj = 0, mseEval = 0, mseWdl = 0, qMseEval = 0, qMseWdl = 0;
        double balRmseCp = 0, qDiffMeanCp = 0, qDiffMaxCp = 0;
        int64_t maxAccAbs = 0;
    };

    ValMetrics evaluateValidation(const std::vector<BulletEntry>& valData, float wdlRef, bool skipCoalesce = false) {
        QuantExport qe = quantizeAndExport("", skipCoalesce);
        const int T = cfg.threads;
        const size_t N = valData.size();
        const int HL = cfg.hl;
        const int P  = HL / 2;
        const int QA = cfg.qa;
        const int QB = cfg.qb;
        const double SCALE = double(cfg.evalScale);
        const int64_t skipDenom = int64_t(QA) * QA * QB;

        struct Partial {
            double lossObj = 0, mseEval = 0, mseWdl = 0, qMseEval = 0, qMseWdl = 0, balSq = 0, qDiffSum = 0, qDiffMax = 0;
            int64_t balCnt = 0, maxAccAbs = 0;
        };
        std::vector<Partial> parts(T);
        std::vector<std::thread> workers;

        for (int t = 0; t < T; ++t) {
            workers.emplace_back([&, t]() {
                size_t lo = (N * t) / T, hi = (N * (t + 1)) / T;
                Partial pt;
                std::vector<int16_t> accS(HL), accN(HL);
                std::vector<uint8_t> pwU8(HL);
                std::vector<float> fS(HL), fN(HL), fPw(HL);

                for (size_t idx = lo; idx < hi; ++idx) {
                    DecodedPos dp;
                    decodeBullet(valData[idx], cfg, wdlRef, dp);
                    const int ob = dp.oBucket;

                    // Quantized inference (exact mirror of engine!)
                    std::memcpy(accS.data(), qe.qFtB.data(), HL * sizeof(int16_t));
                    std::memcpy(accN.data(), qe.qFtB.data(), HL * sizeof(int16_t));
                    for (int k = 0; k < dp.nPieces; ++k) {
                        const int16_t* rs = &qe.qFtW[size_t(dp.stmFeats[k]) * HL];
                        const int16_t* rn = &qe.qFtW[size_t(dp.nstmFeats[k]) * HL];
                        for (int j = 0; j < HL; ++j) {
                            accS[j] = int16_t(accS[j] + rs[j]);
                            accN[j] = int16_t(accN[j] + rn[j]);
                        }
                    }

                    // SCReLU skip + Pairwise uint8
                    const int16_t* skS = &qe.qSkipW[size_t(ob) * 2 * HL];
                    const int16_t* skN = skS + HL;
                    int64_t skipSum = 0;
                    for (int j = 0; j < HL; ++j) {
                        int aS = std::abs(int(accS[j])), aN = std::abs(int(accN[j]));
                        if (aS > pt.maxAccAbs) pt.maxAccAbs = aS;
                        if (aN > pt.maxAccAbs) pt.maxAccAbs = aN;
                        int vS = std::clamp(int(accS[j]), 0, QA);
                        int vN = std::clamp(int(accN[j]), 0, QA);
                        skipSum += int64_t(vS * vS) * int(skS[j]) + int64_t(vN * vN) * int(skN[j]);
                    }
                    for (int j = 0; j < P; ++j) {
                        int uS = std::clamp(int(accS[j]), 0, QA);
                        int vS = std::clamp(int(accS[j + P]), 0, QA);
                        int uN = std::clamp(int(accN[j]), 0, QA);
                        int vN = std::clamp(int(accN[j + P]), 0, QA);
                        pwU8[j]     = uint8_t((uS * vS) >> 8);
                        pwU8[P + j] = uint8_t((uN * vN) >> 8);
                    }

                    // Quantized L1 (HL -> 16)
                    int32_t z1q[H1];
                    for (int j = 0; j < H1; ++j) z1q[j] = qe.qB1[ob * H1 + j];
                    const int8_t* qw1 = &qe.qW1[size_t(ob) * HL * H1];
                    for (int p4 = 0; p4 < HL / 4; ++p4) {
                        uint32_t x4;
                        std::memcpy(&x4, &pwU8[p4 * 4], 4);
                        if (x4 == 0) continue;
                        for (int j = 0; j < H1; ++j) {
                            const int8_t* w4 = &qw1[(p4 * H1 + j) * 4];
                            z1q[j] += int(pwU8[p4 * 4 + 0]) * int(w4[0])
                                    + int(pwU8[p4 * 4 + 1]) * int(w4[1])
                                    + int(pwU8[p4 * 4 + 2]) * int(w4[2])
                                    + int(pwU8[p4 * 4 + 3]) * int(w4[3]);
                        }
                    }
                    uint8_t a1q[H1];
                    for (int j = 0; j < H1; ++j) {
                        int c1 = std::clamp(z1q[j] >> 6, 0, 127);
                        a1q[j] = uint8_t((c1 * c1) >> 7);
                    }

                    // Quantized L2 (16 -> 32)
                    int32_t z2q[H2];
                    for (int k = 0; k < H2; ++k) z2q[k] = qe.qB2[ob * H2 + k];
                    const int8_t* qw2 = &qe.qW2[size_t(ob) * H1 * H2];
                    for (int j4 = 0; j4 < H1 / 4; ++j4) {
                        for (int k = 0; k < H2; ++k) {
                            const int8_t* w4 = &qw2[(j4 * H2 + k) * 4];
                            z2q[k] += int(a1q[j4 * 4 + 0]) * int(w4[0])
                                    + int(a1q[j4 * 4 + 1]) * int(w4[1])
                                    + int(a1q[j4 * 4 + 2]) * int(w4[2])
                                    + int(a1q[j4 * 4 + 3]) * int(w4[3]);
                        }
                    }
                    // Quantized L3 (32 -> 1)
                    int64_t deepSum = qe.qB3[ob];
                    for (int k = 0; k < H2; ++k) {
                        int c2 = std::clamp(z2q[k] >> 6, 0, 127);
                        int a2 = (c2 * c2) >> 7;
                        deepSum += int64_t(a2) * int(qe.qW3[ob * H2 + k]);
                    }

                    double qOut = double(skipSum + int64_t(qe.qSkipB[ob]) * QA) / double(skipDenom)
                                + double(deepSum) / (128.0 * 512.0);
                    double qCp = qOut * SCALE;

                    // Float forward for exact qDiff tracking (every 4th position to keep val <1s!)
                    double predQ = fastSigmoid(float(qOut));
                    double fOut = qOut;
                    if ((idx & 3) == 0) {
                        double skF = skipBiasW[ob];
                        for (int blk = 0; blk < nBlocks; ++blk) {
                            const float* effBlk = ftEff.ptr + size_t(blk) * nIn * BLOCK_W;
                            const float* bPtr = ftBiasW.ptr + size_t(blk) * BLOCK_W;
                            float sArr[BLOCK_W], nArr[BLOCK_W];
                            std::memcpy(sArr, bPtr, BLOCK_W * sizeof(float));
                            std::memcpy(nArr, bPtr, BLOCK_W * sizeof(float));
                            for (int k = 0; k < dp.nPieces; ++k) {
                                const float* rs = effBlk + size_t(dp.stmFeats[k]) * BLOCK_W;
                                const float* rn = effBlk + size_t(dp.nstmFeats[k]) * BLOCK_W;
                                for (int j = 0; j < BLOCK_W; ++j) { sArr[j] += rs[j]; nArr[j] += rn[j]; }
                            }
                            const float* wS = skipW.ptr + (size_t(blk) * cfg.oBuckets + ob) * 2 * BLOCK_W;
                            const float* wN = wS + BLOCK_W;
                            for (int j = 0; j < BLOCK_W; ++j) {
                                float cs = std::clamp(sArr[j], 0.0f, 1.0f);
                                float cn = std::clamp(nArr[j], 0.0f, 1.0f);
                                skF += double(cs * cs * wS[j] + cn * cn * wN[j]);
                            }
                            for (int j = 0; j < PW_BLK; ++j) {
                                fPw[blk * PW_BLK + j]     = std::clamp(sArr[j], 0.0f, 1.0f) * std::clamp(sArr[PW_BLK + j], 0.0f, 1.0f);
                                fPw[P + blk * PW_BLK + j] = std::clamp(nArr[j], 0.0f, 1.0f) * std::clamp(nArr[PW_BLK + j], 0.0f, 1.0f);
                            }
                        }
                        float z1f[H1], a1f[H1];
                        for (int j = 0; j < H1; ++j) z1f[j] = b1W[ob * H1 + j];
                        const float* w1Ob = w1W.ptr + size_t(ob) * HL * H1;
                        for (int p = 0; p < HL; ++p) {
                            float xp = fPw[p];
                            if (xp == 0.0f) continue;
                            for (int j = 0; j < H1; ++j) z1f[j] += xp * w1Ob[p * H1 + j];
                        }
                        for (int j = 0; j < H1; ++j) { float c = std::clamp(z1f[j], 0.0f, 1.0f); a1f[j] = c * c; }
                        float z2f[H2];
                        for (int k = 0; k < H2; ++k) z2f[k] = b2W[ob * H2 + k];
                        const float* w2Ob = w2W.ptr + size_t(ob) * H1 * H2;
                        for (int j = 0; j < H1; ++j) {
                            for (int k = 0; k < H2; ++k) z2f[k] += a1f[j] * w2Ob[j * H2 + k];
                        }
                        double dpF = b3W[ob];
                        for (int k = 0; k < H2; ++k) { float c = std::clamp(z2f[k], 0.0f, 1.0f); dpF += double(c * c * w3W[ob * H2 + k]); }
                        fOut = skF + dpF;
                        double qd = std::abs(fOut * SCALE - qCp);
                        pt.qDiffSum += qd * 4.0;
                        if (qd > pt.qDiffMax) pt.qDiffMax = qd;
                    }

                    double predF = fastSigmoid(float(fOut));
                    double diffObj = std::abs(predQ - double(dp.target));
                    pt.lossObj  += (cfg.lossPow == 2.0f) ? (diffObj * diffObj) : std::pow(diffObj, double(cfg.lossPow));
                    double de = predF - double(dp.evalWdl);
                    double dw = predF - double(dp.gameWdl);
                    double dqe = predQ - double(dp.evalWdl);
                    double dqw = predQ - double(dp.gameWdl);
                    pt.mseEval  += de * de;
                    pt.mseWdl   += dw * dw;
                    pt.qMseEval += dqe * dqe;
                    pt.qMseWdl  += dqw * dqw;
                    if (std::abs(dp.score) <= 400) {
                        double ecp = qCp - double(dp.score);
                        pt.balSq += ecp * ecp;
                        pt.balCnt++;
                    }
                }
                parts[t] = pt;
            });
        }
        for (auto& th : workers) th.join();

        ValMetrics m;
        int64_t balCnt = 0;
        for (const auto& pt : parts) {
            m.lossObj     += pt.lossObj;
            m.mseEval     += pt.mseEval;
            m.mseWdl      += pt.mseWdl;
            m.qMseEval    += pt.qMseEval;
            m.qMseWdl     += pt.qMseWdl;
            m.balRmseCp   += pt.balSq;
            m.qDiffMeanCp += pt.qDiffSum;
            m.qDiffMaxCp   = std::max(m.qDiffMaxCp, pt.qDiffMax);
            m.maxAccAbs    = std::max(m.maxAccAbs, pt.maxAccAbs);
            balCnt        += pt.balCnt;
        }
        m.lossObj     /= double(N);
        m.mseEval     /= double(N);
        m.mseWdl      /= double(N);
        m.qMseEval    /= double(N);
        m.qMseWdl     /= double(N);
        m.qDiffMeanCp /= double(N);
        m.balRmseCp    = std::sqrt(m.balRmseCp / double(std::max<int64_t>(1, balCnt)));
        return m;
    }

    void saveCheckpoint(const std::string& path) {
        if (path.empty()) return;
        std::ofstream out(path, std::ios::binary);
        if (!out) return;
        uint32_t magic = 0x44434B50u; // "DCKP"
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&cfg.kBuckets), sizeof(cfg.kBuckets));
        out.write(reinterpret_cast<const char*>(&cfg.hl), sizeof(cfg.hl));
        out.write(reinterpret_cast<const char*>(&cfg.oBuckets), sizeof(cfg.oBuckets));
        out.write(reinterpret_cast<const char*>(&cfg.factorized), sizeof(cfg.factorized));
        out.write(reinterpret_cast<const char*>(&adamStep), sizeof(adamStep));
        auto wb = [&](const AlignedBuf<float>& b) { out.write(reinterpret_cast<const char*>(b.ptr), b.count * sizeof(float)); };
        wb(ftBucketW); wb(ftBucketM); wb(ftBucketV);
        if (cfg.factorized) { wb(ftSharedW); wb(ftSharedM); wb(ftSharedV); }
        wb(ftBiasW); wb(ftBiasM); wb(ftBiasV);
        wb(skipW); wb(skipM); wb(skipV);
        out.write(reinterpret_cast<const char*>(skipBiasW), sizeof(skipBiasW));
        out.write(reinterpret_cast<const char*>(skipBiasM), sizeof(skipBiasM));
        out.write(reinterpret_cast<const char*>(skipBiasV), sizeof(skipBiasV));
        wb(w1W); wb(w1M); wb(w1V); wb(b1W); wb(b1M); wb(b1V);
        wb(w2W); wb(w2M); wb(w2V); wb(b2W); wb(b2M); wb(b2V);
        wb(w3W); wb(w3M); wb(w3V);
        out.write(reinterpret_cast<const char*>(b3W), sizeof(b3W));
        out.write(reinterpret_cast<const char*>(b3M), sizeof(b3M));
        out.write(reinterpret_cast<const char*>(b3V), sizeof(b3V));
    }

    bool loadCheckpoint(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        uint32_t magic = 0; int kb, hl, ob, fac;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&kb), sizeof(kb));
        in.read(reinterpret_cast<char*>(&hl), sizeof(hl));
        in.read(reinterpret_cast<char*>(&ob), sizeof(ob));
        in.read(reinterpret_cast<char*>(&fac), sizeof(fac));
        if (magic != 0x44434B50u || kb != cfg.kBuckets || hl != cfg.hl || ob != cfg.oBuckets || fac != cfg.factorized) return false;
        in.read(reinterpret_cast<char*>(&adamStep), sizeof(adamStep));
        auto rb = [&](AlignedBuf<float>& b) { in.read(reinterpret_cast<char*>(b.ptr), b.count * sizeof(float)); };
        rb(ftBucketW); rb(ftBucketM); rb(ftBucketV);
        if (cfg.factorized) { rb(ftSharedW); rb(ftSharedM); rb(ftSharedV); }
        rb(ftBiasW); rb(ftBiasM); rb(ftBiasV);
        rb(skipW); rb(skipM); rb(skipV);
        in.read(reinterpret_cast<char*>(skipBiasW), sizeof(skipBiasW));
        in.read(reinterpret_cast<char*>(skipBiasM), sizeof(skipBiasM));
        in.read(reinterpret_cast<char*>(skipBiasV), sizeof(skipBiasV));
        rb(w1W); rb(w1M); rb(w1V); rb(b1W); rb(b1M); rb(b1V);
        rb(w2W); rb(w2M); rb(w2V); rb(b2W); rb(b2M); rb(b2V);
        rb(w3W); rb(w3M); rb(w3V);
        in.read(reinterpret_cast<char*>(b3W), sizeof(b3W));
        in.read(reinterpret_cast<char*>(b3M), sizeof(b3M));
        in.read(reinterpret_cast<char*>(b3V), sizeof(b3V));
        coalesceAllBlocks();
        return bool(in);
    }

    void train() {
        std::vector<BulletEntry> valData;
        {
            std::ifstream vf(cfg.valPath, std::ios::binary | std::ios::ate);
            size_t sz = size_t(vf.tellg()); vf.seekg(0);
            valData.resize(sz / sizeof(BulletEntry));
            vf.read(reinterpret_cast<char*>(valData.data()), valData.size() * sizeof(BulletEntry));
        }
        std::ifstream tf(cfg.trainPath, std::ios::binary | std::ios::ate);
        const int64_t fileRecords = int64_t(tf.tellg()) / int64_t(sizeof(BulletEntry));
        const int64_t totalPos = (cfg.maxPos > 0) ? cfg.maxPos : (int64_t(cfg.epochs) * fileRecords);
        const int64_t totalBatches = totalPos / cfg.batchSize;
        const size_t chunkRecords = size_t(cfg.chunkM) * 1000000ULL;
        std::vector<BulletEntry> chunkBuf(chunkRecords);

        std::cout << "=== Gemini 4 DEEP Residual NNUE AVX2 Trainer (v2) ===\n"
                  << "  Arch:      (768x" << cfg.kBuckets << " -> " << cfg.hl
                  << ")x2 -> [SCReLU_skip + Pairwise(" << cfg.hl << ")->16->32->1] x " << cfg.oBuckets
                  << " | Factorized=" << cfg.factorized << "\n"
                  << "  Schedule:  " << (double(totalPos) / 1e6) << "M pos (" << totalBatches
                  << " batches of " << cfg.batchSize << "), LR " << cfg.lrStart << " -> " << cfg.lrEnd
                  << ", WDL " << cfg.wdlStart << " -> " << cfg.wdlEnd << ", threads=" << cfg.threads << "\n" << std::flush;

        if (!cfg.resumeCkptPath.empty()) {
            if (!loadCheckpoint(cfg.resumeCkptPath)) { std::cerr << "Resume failed\n"; std::exit(1); }
            std::cout << "  Resumed ckpt: " << cfg.resumeCkptPath << " (step=" << adamStep << ")\n";
        }

        const int T = cfg.threads;
        FastBarrier bar(T);
        std::atomic<bool> stopPool{false};
        std::atomic<int> workBlk{0}, curMbOff{0}, curMbCnt{0}, curPhase{0};
        const BulletEntry* curBatchSrc = nullptr;
        float curWdl = cfg.wdlStart, curLr = cfg.lrStart, curBc1 = 1.0f, curBc2 = 1.0f;

        std::vector<DeepHeadGrads> tGrads(T);
        for (int t = 0; t < T; ++t) tGrads[t].init(cfg.oBuckets, cfg.hl);

        auto execPhase = [&](int tid, int phase, int mbOff, int mbCnt) {
            if (phase == 0) {
                int lo = (cfg.batchSize * tid) / T, hi = (cfg.batchSize * (tid + 1)) / T;
                for (int i = lo; i < hi; ++i) decodeBullet(curBatchSrc[i], cfg, curWdl, batchDec[i]);
                tGrads[tid].zero();
            } else if (phase == 1) {
                while (true) {
                    int blk = workBlk.fetch_add(1, std::memory_order_relaxed);
                    if (blk >= nBlocks) break;
                    forwardBlock(blk, mbOff, mbCnt);
                }
            } else if (phase == 2) {
                int lo = (mbCnt * tid) / T, hi = (mbCnt * (tid + 1)) / T;
                deepForwardBackwardRange(mbOff, lo, hi, tGrads[tid]);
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
        };

        std::vector<std::thread> pool;
        for (int t = 1; t < T; ++t) {
            pool.emplace_back([&, t]() {
                while (true) {
                    bar.wait();
                    if (stopPool.load(std::memory_order_acquire)) break;
                    execPhase(t, curPhase.load(std::memory_order_relaxed),
                              curMbOff.load(std::memory_order_relaxed),
                              curMbCnt.load(std::memory_order_relaxed));
                    bar.wait();
                }
            });
        }

        auto runPhase = [&](int phase, int mbOff = 0, int mbCnt = 0) {
            curPhase.store(phase, std::memory_order_relaxed);
            curMbOff.store(mbOff, std::memory_order_relaxed);
            curMbCnt.store(mbCnt, std::memory_order_relaxed);
            workBlk.store(0, std::memory_order_relaxed);
            bar.wait();
            execPhase(0, phase, mbOff, mbCnt);
            bar.wait();
        };

        // SWA buffers
        AlignedBuf<float> swaFtEff, swaFtBias, swaSkipW, swaW1, swaB1, swaW2, swaB2, swaW3;
        double swaSkipB[MAX_OB] = {}, swaB3[MAX_OB] = {};
        int swaCount = 0;
        if (cfg.swaStart < 1.0f) {
            swaFtEff.alloc(ftEff.count); swaFtBias.alloc(ftBiasW.count); swaSkipW.alloc(skipW.count);
            swaW1.alloc(w1W.count); swaB1.alloc(b1W.count);
            swaW2.alloc(w2W.count); swaB2.alloc(b2W.count); swaW3.alloc(w3W.count);
        }

        auto tStart = std::chrono::steady_clock::now();
        auto tLast = tStart;
        int64_t posSeen = 0, batchesDone = 0, filePos = 0;
        int64_t nextValPos = (cfg.valEveryM > 0) ? (int64_t(cfg.valEveryM) * 1000000LL) : fileRecords;
        double trainLossAccum = 0.0;
        int64_t trainLossPos = 0;
        double bestValObj = 1e9;
        uint64_t epochWrap = 0;
        const float valRefWdl = 0.5f * (cfg.wdlStart + cfg.wdlEnd);

        tf.seekg(0);
        while (batchesDone < totalBatches) {
            int64_t remInFile = fileRecords - filePos;
            if (remInFile < cfg.batchSize) {
                epochWrap++;
                int64_t startRec = int64_t((epochWrap * 4099ULL) % uint64_t(cfg.batchSize));
                tf.clear();
                tf.seekg(startRec * int64_t(sizeof(BulletEntry)));
                filePos = startRec;
                remInFile = fileRecords - filePos;
            }
            size_t toRead = (size_t(std::min<int64_t>(remInFile, int64_t(chunkRecords))) / cfg.batchSize) * cfg.batchSize;
            tf.read(reinterpret_cast<char*>(chunkBuf.data()), toRead * sizeof(BulletEntry));
            filePos += int64_t(toRead);

            for (size_t off = 0; off + cfg.batchSize <= toRead && batchesDone < totalBatches; off += cfg.batchSize) {
                double progress = double(batchesDone) / double(std::max<int64_t>(1, totalBatches));
                curLr = cfg.lrEnd + 0.5f * (cfg.lrStart - cfg.lrEnd) * (1.0f + std::cos(float(M_PI * progress)));
                curWdl = cfg.wdlStart + float(progress) * (cfg.wdlEnd - cfg.wdlStart);
                curBatchSrc = chunkBuf.data() + off;

                runPhase(0);
                for (int mbOff = 0; mbOff < cfg.batchSize; mbOff += cfg.microBatch) {
                    int mbCnt = std::min(cfg.microBatch, cfg.batchSize - mbOff);
                    runPhase(1, mbOff, mbCnt);
                    runPhase(2, mbOff, mbCnt);
                    runPhase(3, mbOff, mbCnt);
                }
                for (int t = 0; t < T; ++t) trainLossAccum += tGrads[t].lossSum;
                trainLossPos += cfg.batchSize;

                adamStep++;
                curBc1 = 1.0f - std::pow(0.9f, float(adamStep));
                curBc2 = 1.0f - std::pow(0.999f, float(adamStep));
                runPhase(4);
                adamStepDeepHead(tGrads, curLr, curBc1, curBc2);

                batchesDone++;
                posSeen += cfg.batchSize;

                if (cfg.swaStart < 1.0f && progress >= double(cfg.swaStart) && ((batchesDone & 31) == 0 || batchesDone == totalBatches)) {
                    for (size_t i = 0; i < ftEff.count; ++i) swaFtEff[i] += ftEff[i];
                    for (size_t i = 0; i < ftBiasW.count; ++i) swaFtBias[i] += ftBiasW[i];
                    for (size_t i = 0; i < skipW.count; ++i) swaSkipW[i] += skipW[i];
                    for (size_t i = 0; i < w1W.count; ++i) swaW1[i] += w1W[i];
                    for (size_t i = 0; i < b1W.count; ++i) swaB1[i] += b1W[i];
                    for (size_t i = 0; i < w2W.count; ++i) swaW2[i] += w2W[i];
                    for (size_t i = 0; i < b2W.count; ++i) swaB2[i] += b2W[i];
                    for (size_t i = 0; i < w3W.count; ++i) swaW3[i] += w3W[i];
                    for (int o = 0; o < cfg.oBuckets; ++o) { swaSkipB[o] += skipBiasW[o]; swaB3[o] += b3W[o]; }
                    swaCount++;
                }

                if (posSeen >= nextValPos || batchesDone == totalBatches) {
                    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tLast).count();
                    double trLoss = trainLossAccum / double(std::max<int64_t>(1, trainLossPos));
                    trainLossAccum = 0.0; trainLossPos = 0;

                    ValMetrics vm = evaluateValidation(valData, valRefWdl);
                    bool improved = (vm.lossObj < bestValObj);
                    if (improved) {
                        bestValObj = vm.lossObj;
                        quantizeAndExport(cfg.exportPath);
                    }
                    std::cout << std::fixed
                              << "[pos=" << std::setw(7) << std::setprecision(1) << (double(posSeen) / 1e6) << "M"
                              << " | ep=" << std::setprecision(2) << (double(posSeen) / double(fileRecords))
                              << " | lr=" << std::scientific << std::setprecision(2) << curLr << std::fixed
                              << " | wdl=" << std::setprecision(2) << curWdl
                              << "] trLoss=" << std::setprecision(6) << trLoss
                              << " | valObj=" << vm.lossObj
                              << " | qEvalMSE=" << vm.qMseEval << " (f=" << vm.mseEval << ")"
                              << " | qWdlMSE=" << vm.qMseWdl
                              << " | balRMSE=" << std::setprecision(1) << vm.balRmseCp << "cp"
                              << " | qDiff=" << std::setprecision(2) << vm.qDiffMeanCp << "/" << vm.qDiffMaxCp << "cp"
                              << " | speed=" << std::setprecision(2) << (double(posSeen) / std::max(1e-6, elapsed) / 1e6) << "M/s"
                              << " (" << std::setprecision(1) << elapsed << "s, +" << dt << "s)"
                              << (improved ? " *BEST*" : "") << "\n" << std::flush;
                    tLast = std::chrono::steady_clock::now();
                    nextValPos += (cfg.valEveryM > 0) ? (int64_t(cfg.valEveryM) * 1000000LL) : fileRecords;
                }
            }
        }

        stopPool.store(true, std::memory_order_release);
        bar.wait();
        for (auto& th : pool) th.join();

        if (!cfg.saveCkptPath.empty()) {
            saveCheckpoint(cfg.saveCkptPath);
            std::cout << "Saved checkpoint: " << cfg.saveCkptPath << "\n";
        }
        if (swaCount >= 2) {
            float inv = 1.0f / float(swaCount);
            for (size_t i = 0; i < ftEff.count; ++i) ftEff[i] = swaFtEff[i] * inv;
            for (size_t i = 0; i < ftBiasW.count; ++i) ftBiasW[i] = swaFtBias[i] * inv;
            for (size_t i = 0; i < skipW.count; ++i) skipW[i] = swaSkipW[i] * inv;
            for (size_t i = 0; i < w1W.count; ++i) w1W[i] = swaW1[i] * inv;
            for (size_t i = 0; i < b1W.count; ++i) b1W[i] = swaB1[i] * inv;
            for (size_t i = 0; i < w2W.count; ++i) w2W[i] = swaW2[i] * inv;
            for (size_t i = 0; i < b2W.count; ++i) b2W[i] = swaB2[i] * inv;
            for (size_t i = 0; i < w3W.count; ++i) w3W[i] = swaW3[i] * inv;
            for (int o = 0; o < cfg.oBuckets; ++o) { skipBiasW[o] = float(swaSkipB[o] * inv); b3W[o] = float(swaB3[o] * inv); }
            ValMetrics swaM = evaluateValidation(valData, valRefWdl, true);
            bool swaBetter = (swaM.lossObj < bestValObj);
            if (swaBetter) {
                bestValObj = swaM.lossObj;
                quantizeAndExport(cfg.exportPath, true);
            }
            std::cout << std::fixed
                      << "[SWA (" << swaCount << " snaps)] valObj=" << std::setprecision(6) << swaM.lossObj
                      << " | qEvalMSE=" << swaM.qMseEval << " | qWdlMSE=" << swaM.qMseWdl
                      << " | balRMSE=" << std::setprecision(1) << swaM.balRmseCp << "cp"
                      << " | qDiff=" << std::setprecision(2) << swaM.qDiffMeanCp << "/" << swaM.qDiffMaxCp << "cp"
                      << (swaBetter ? " *SWA_BEST*" : " (kept prev best)") << "\n" << std::flush;
        }
        std::cout << "Deep training complete. Best valObj=" << std::fixed << std::setprecision(6)
                  << bestValObj << " -> exported " << cfg.exportPath << "\n";
    }
};

int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--train") cfg.trainPath = next();
        else if (a == "--val") cfg.valPath = next();
        else if (a == "--export") cfg.exportPath = next();
        else if (a == "--save-ckpt") cfg.saveCkptPath = next();
        else if (a == "--resume") cfg.resumeCkptPath = next();
        else if (a == "--kbuckets") cfg.kBuckets = std::stoi(next());
        else if (a == "--hl") cfg.hl = std::stoi(next());
        else if (a == "--obuckets") cfg.oBuckets = std::stoi(next());
        else if (a == "--factorized") cfg.factorized = std::stoi(next());
        else if (a == "--threads") cfg.threads = std::stoi(next());
        else if (a == "--batch") cfg.batchSize = std::stoi(next());
        else if (a == "--micro") cfg.microBatch = std::stoi(next());
        else if (a == "--epochs") cfg.epochs = std::stoi(next());
        else if (a == "--max-pos") cfg.maxPos = std::stoll(next());
        else if (a == "--val-every-m") cfg.valEveryM = std::stoi(next());
        else if (a == "--lr") cfg.lrStart = std::stof(next());
        else if (a == "--lr-min") cfg.lrEnd = std::stof(next());
        else if (a == "--ft-wd") cfg.ftBucketWd = std::stof(next());
        else if (a == "--deep-wd") cfg.deepWd = std::stof(next());
        else if (a == "--wdl") { float w = std::stof(next()); cfg.wdlStart = cfg.wdlEnd = w; }
        else if (a == "--wdl-start") cfg.wdlStart = std::stof(next());
        else if (a == "--wdl-end") cfg.wdlEnd = std::stof(next());
        else if (a == "--loss-pow") cfg.lossPow = std::stof(next());
        else if (a == "--swa-start") cfg.swaStart = std::stof(next());
        else if (a == "--seed") cfg.seed = std::stoull(next());
        else if (a == "--export-only") cfg.exportOnly = true;
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }
    DeepTrainer tr(cfg);
    if (cfg.exportOnly) {
        if (!tr.loadCheckpoint(cfg.resumeCkptPath)) return 1;
        tr.quantizeAndExport(cfg.exportPath);
        return 0;
    }
    tr.train();
    return 0;
}
