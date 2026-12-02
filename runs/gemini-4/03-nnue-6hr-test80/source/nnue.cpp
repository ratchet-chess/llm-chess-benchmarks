#include "nnue.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

// Embed quantized NNUE weights directly into read-only data (64-byte aligned, standalone binary)
#ifdef _WIN32
__asm__(
    ".section .rdata,\"dr\"\n"
    ".balign 64\n"
    ".globl g_nnueDataStart\n"
    "g_nnueDataStart:\n"
    ".incbin \"nnue_weights.bin\"\n"
    ".globl g_nnueDataEnd\n"
    "g_nnueDataEnd:\n"
    ".text\n"
);
#else
__asm__(
    ".section .rodata\n"
    ".balign 64\n"
    ".global g_nnueDataStart\n"
    "g_nnueDataStart:\n"
    ".incbin \"nnue_weights.bin\"\n"
    ".global g_nnueDataEnd\n"
    "g_nnueDataEnd:\n"
    ".previous\n"
);
#endif

extern "C" {
    extern const uint8_t g_nnueDataStart[];
    extern const uint8_t g_nnueDataEnd[];
}

namespace NNUE {

NetworkView g_net{};

namespace {

alignas(64) std::vector<uint8_t> g_loadedFileBuf;
alignas(64) uint16_t g_nnzLut[256][8];
bool g_nnzLutReady = false;

void initNnzLut() {
    if (g_nnzLutReady) return;
    for (int m = 0; m < 256; ++m) {
        int c = 0;
        for (int b = 0; b < 8; ++b) {
            if (m & (1 << b)) g_nnzLut[m][c++] = uint16_t(b);
        }
        while (c < 8) g_nnzLut[m][c++] = 0;
    }
    g_nnzLutReady = true;
}

bool bindBuffer(const uint8_t* base, size_t sizeBytes) {
    if (sizeBytes < sizeof(NNUEFormat::Header)) return false;
    const auto* hdr = reinterpret_cast<const NNUEFormat::Header*>(base);
    constexpr uint32_t EXPECTED_VER = (NNUEArch::ACT_MODE == NNUEFormat::ACT_DEEP_RESIDUAL)
                                    ? NNUEFormat::VERSION_DEEP : NNUEFormat::VERSION;
    if (hdr->magic != NNUEFormat::MAGIC || hdr->version != EXPECTED_VER) return false;
    if (int(hdr->kBuckets) != NNUEArch::K_BUCKETS ||
        int(hdr->hl)       != NNUEArch::HL ||
        int(hdr->oBuckets) != NNUEArch::O_BUCKETS ||
        int(hdr->actMode)  != NNUEArch::ACT_MODE ||
        int(hdr->qa)       != NNUEArch::QA ||
        int(hdr->qb)       != NNUEArch::QB) {
        return false;
    }

    constexpr size_t N_IN    = size_t(NNUEArch::K_BUCKETS) * 768;
    constexpr size_t HL      = size_t(NNUEArch::HL);
    constexpr size_t OB      = size_t(NNUEArch::O_BUCKETS);

    const size_t offFtW = sizeof(NNUEFormat::Header);
    const size_t offFtB = offFtW + N_IN * HL * sizeof(int16_t);
    const size_t offL1W = offFtB + HL * sizeof(int16_t);

    if constexpr (NNUEArch::ACT_MODE == NNUEFormat::ACT_DEEP_RESIDUAL) {
        constexpr size_t H1 = 16;
        constexpr size_t H2 = 32;
        if (hdr->reserved[0] != H1 || hdr->reserved[1] != H2) return false;
        const size_t offL1B = offL1W + OB * 2 * HL * sizeof(int16_t);
        const size_t offW1  = offL1B + OB * sizeof(int32_t);
        const size_t offB1  = offW1  + OB * HL * H1 * sizeof(int8_t);
        const size_t offW2  = offB1  + OB * H1 * sizeof(int32_t);
        const size_t offB2  = offW2  + OB * H1 * H2 * sizeof(int8_t);
        const size_t offW3  = offB2  + OB * H2 * sizeof(int32_t);
        const size_t offB3  = offW3  + OB * H2 * sizeof(int16_t);
        const size_t need   = offB3  + OB * sizeof(int32_t);
        if (sizeBytes < need) return false;

        g_net.header    = hdr;
        g_net.ftWeights = reinterpret_cast<const int16_t*>(base + offFtW);
        g_net.ftBiases  = reinterpret_cast<const int16_t*>(base + offFtB);
        g_net.l1Weights = reinterpret_cast<const int16_t*>(base + offL1W);
        g_net.l1Biases  = reinterpret_cast<const int32_t*>(base + offL1B);
        g_net.deepW1    = reinterpret_cast<const int8_t*>(base + offW1);
        g_net.deepB1    = reinterpret_cast<const int32_t*>(base + offB1);
        g_net.deepW2    = reinterpret_cast<const int8_t*>(base + offW2);
        g_net.deepB2    = reinterpret_cast<const int32_t*>(base + offB2);
        g_net.deepW3    = reinterpret_cast<const int16_t*>(base + offW3);
        g_net.deepB3    = reinterpret_cast<const int32_t*>(base + offB3);
        g_net.evalScale = NNUEArch::SCALE;
        return true;
    } else {
        constexpr size_t L1_HALF = (NNUEArch::ACT_MODE == NNUEFormat::ACT_SCRELU) ? HL : (HL / 2);
        const size_t offL1B = offL1W + OB * 2 * L1_HALF * sizeof(int16_t);
        const size_t need   = offL1B + OB * sizeof(int32_t);
        if (sizeBytes < need) return false;

        g_net.header    = hdr;
        g_net.ftWeights = reinterpret_cast<const int16_t*>(base + offFtW);
        g_net.ftBiases  = reinterpret_cast<const int16_t*>(base + offFtB);
        g_net.l1Weights = reinterpret_cast<const int16_t*>(base + offL1W);
        g_net.l1Biases  = reinterpret_cast<const int32_t*>(base + offL1B);
        g_net.evalScale = NNUEArch::SCALE;
        return true;
    }
}

#ifdef __AVX2__
inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s4 = _mm_add_epi32(lo, hi);
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s1);
}
#endif

inline void applyDelta(const Position& pos, Color persp,
                       const int16_t* src, int16_t* dst, const DirtyPiece& dp) {
    constexpr int HL = NNUEArch::HL;
    const int ksq = pos.kingSq(persp);
    const int perspKsq = (persp == WHITE) ? ksq : (ksq ^ 56);
    const int hm = NNUEFormat::kingMirrorMask(perspKsq);
    const int kbBase = NNUEFormat::kingBucket(NNUEArch::K_BUCKETS, perspKsq) * 768;

    auto featPtr = [&](uint8_t c, uint8_t pt, uint8_t sq) -> const int16_t* {
        int relSide = (int(c) == int(persp)) ? 0 : 1;
        int relSq = ((persp == WHITE) ? int(sq) : (int(sq) ^ 56)) ^ hm;
        int feat = kbBase + (relSide * 6 + int(pt)) * 64 + relSq;
        return g_net.ftWeights + size_t(feat) * HL;
    };

    if (dp.nSub == 1 && dp.nAdd == 1) {
        const int16_t* s0 = featPtr(dp.subColor[0], dp.subPt[0], dp.subSq[0]);
        const int16_t* a0 = featPtr(dp.addColor[0], dp.addPt[0], dp.addSq[0]);
#ifdef __AVX2__
        for (int i = 0; i < HL; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 0)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 48)));

            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 0)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 48)));

            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0),  v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
        }
#else
        for (int i = 0; i < HL; ++i) dst[i] = int16_t(src[i] - s0[i] + a0[i]);
#endif
    } else if (dp.nSub == 2 && dp.nAdd == 1) {
        const int16_t* s0 = featPtr(dp.subColor[0], dp.subPt[0], dp.subSq[0]);
        const int16_t* s1 = featPtr(dp.subColor[1], dp.subPt[1], dp.subSq[1]);
        const int16_t* a0 = featPtr(dp.addColor[0], dp.addPt[0], dp.addSq[0]);
#ifdef __AVX2__
        for (int i = 0; i < HL; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 0)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 48)));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i + 0)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i + 48)));

            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 0)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 48)));

            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0),  v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
        }
#else
        for (int i = 0; i < HL; ++i) dst[i] = int16_t(src[i] - s0[i] - s1[i] + a0[i]);
#endif
    } else if (dp.nSub == 2 && dp.nAdd == 2) {
        const int16_t* s0 = featPtr(dp.subColor[0], dp.subPt[0], dp.subSq[0]);
        const int16_t* s1 = featPtr(dp.subColor[1], dp.subPt[1], dp.subSq[1]);
        const int16_t* a0 = featPtr(dp.addColor[0], dp.addPt[0], dp.addSq[0]);
        const int16_t* a1 = featPtr(dp.addColor[1], dp.addPt[1], dp.addSq[1]);
#ifdef __AVX2__
        for (int i = 0; i < HL; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 0)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + i + 48)));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i + 0)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + i + 48)));

            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 0)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + 48)));

            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i + 0)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i + 48)));

            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0),  v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
        }
#else
        for (int i = 0; i < HL; ++i) dst[i] = int16_t(src[i] - s0[i] - s1[i] + a0[i] + a1[i]);
#endif
    } else {
        std::memcpy(dst, src, HL * sizeof(int16_t));
    }
}

} // namespace

void init() {
    initNnzLut();
    const size_t embeddedBytes = size_t(g_nnueDataEnd - g_nnueDataStart);
    if (!bindBuffer(g_nnueDataStart, embeddedBytes)) {
        std::cerr << "FATAL: Embedded NNUE weights mismatch nnue_arch.h!\n";
        std::exit(1);
    }
}

bool loadFromFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    size_t sz = size_t(in.tellg());
    in.seekg(0);
    // Allocate 64-byte aligned copy in g_loadedFileBuf with padding
    g_loadedFileBuf.resize(sz + 64);
    uintptr_t raw = reinterpret_cast<uintptr_t>(g_loadedFileBuf.data());
    uintptr_t aligned = (raw + 63u) & ~uintptr_t(63u);
    uint8_t* ptr = reinterpret_cast<uint8_t*>(aligned);
    in.read(reinterpret_cast<char*>(ptr), sz);
    if (!in) return false;
    return bindBuffer(ptr, sz);
}

void Context::resetFinny() {
    for (int p = 0; p < 2; ++p) {
        for (int m = 0; m < 2; ++m) {
            for (int kb = 0; kb < NNUEArch::K_BUCKETS; ++kb) {
                FinnyEntry& fe = finny[p][m][kb];
                std::memcpy(fe.acc, g_net.ftBiases, NNUEArch::HL * sizeof(int16_t));
                fe.byColor[0] = 0;
                fe.byColor[1] = 0;
                for (int pt = 0; pt < 6; ++pt) fe.byType[pt] = 0;
            }
        }
    }
    finnyReady = true;
}

void Context::resetRoot(const Position& pos) {
    if (!finnyReady) resetFinny();
    refreshViaFinny(pos, &stack[0], WHITE);
    refreshViaFinny(pos, &stack[0], BLACK);
    stack[0].computed[WHITE] = true;
    stack[0].computed[BLACK] = true;
}

void Context::refreshViaFinny(const Position& pos, AccEntry* entry, Color persp) {
    constexpr int HL = NNUEArch::HL;
    const int ksq = pos.kingSq(persp);
    const int perspKsq = (persp == WHITE) ? ksq : (ksq ^ 56);
    const int hm = NNUEFormat::kingMirrorMask(perspKsq);
    const int kb = NNUEFormat::kingBucket(NNUEArch::K_BUCKETS, perspKsq);
    const int kbBase = kb * 768;

    FinnyEntry& fe = finny[persp][hm ? 1 : 0][kb];

    const int16_t* addPtrs[32];
    const int16_t* subPtrs[32];
    int nAdd = 0, nSub = 0;

    for (int c = 0; c < 2; ++c) {
        int relSideBase = kbBase + ((c == int(persp) ? 0 : 1) * 6) * 64;
        for (int pt = 0; pt < 6; ++pt) {
            Bitboard curBB = pos.colorBB[c] & pos.pieceBB[pt];
            Bitboard oldBB = fe.byColor[c] & fe.byType[pt];
            Bitboard added   = curBB & ~oldBB;
            Bitboard removed = oldBB & ~curBB;
            int featBase = relSideBase + pt * 64;
            while (added) {
                int sq = popLsb(added);
                int rsq = ((persp == WHITE) ? sq : (sq ^ 56)) ^ hm;
                addPtrs[nAdd++] = g_net.ftWeights + size_t(featBase + rsq) * HL;
            }
            while (removed) {
                int sq = popLsb(removed);
                int rsq = ((persp == WHITE) ? sq : (sq ^ 56)) ^ hm;
                subPtrs[nSub++] = g_net.ftWeights + size_t(featBase + rsq) * HL;
            }
        }
    }

    int16_t* feAcc = fe.acc;
    int16_t* dstAcc = entry->acc[persp];

    if (nAdd == 0 && nSub == 0) {
        std::memcpy(dstAcc, feAcc, HL * sizeof(int16_t));
        return;
    }

#ifdef __AVX2__
    for (int i = 0; i < HL; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(feAcc + i + 0));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(feAcc + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(feAcc + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(feAcc + i + 48));

        for (int k = 0; k < nSub; ++k) {
            const int16_t* sp = subPtrs[k] + i;
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 0)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 48)));
        }
        for (int k = 0; k < nAdd; ++k) {
            const int16_t* ap = addPtrs[k] + i;
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(ap + 0)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(ap + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(ap + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(ap + 48)));
        }

        _mm256_store_si256(reinterpret_cast<__m256i*>(feAcc + i + 0),  v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(feAcc + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(feAcc + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(feAcc + i + 48), v3);

        _mm256_store_si256(reinterpret_cast<__m256i*>(dstAcc + i + 0),  v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dstAcc + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dstAcc + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dstAcc + i + 48), v3);
    }
#else
    for (int k = 0; k < nSub; ++k) {
        const int16_t* sp = subPtrs[k];
        for (int i = 0; i < HL; ++i) feAcc[i] = int16_t(feAcc[i] - sp[i]);
    }
    for (int k = 0; k < nAdd; ++k) {
        const int16_t* ap = addPtrs[k];
        for (int i = 0; i < HL; ++i) feAcc[i] = int16_t(feAcc[i] + ap[i]);
    }
    std::memcpy(dstAcc, feAcc, HL * sizeof(int16_t));
#endif

    fe.byColor[0] = pos.colorBB[0];
    fe.byColor[1] = pos.colorBB[1];
    for (int pt = 0; pt < 6; ++pt) fe.byType[pt] = pos.pieceBB[pt];
}

void Context::ensureUpdated(const Position& pos, AccEntry* cur, Color persp) {
    if (cur->computed[persp]) return;

    AccEntry* rootEntry = &stack[0];
    // Fast path: 1-ply update from already-computed parent (most common case)
    if (cur > rootEntry && (cur - 1)->computed[persp] && !cur->dp.needsRefresh(persp)) {
        applyDelta(pos, persp, (cur - 1)->acc[persp], cur->acc[persp], cur->dp);
        cur->computed[persp] = true;
        return;
    }

    AccEntry* anc = cur;
    bool needRefresh = false;

    while (anc > rootEntry && !anc->computed[persp]) {
        if (anc->dp.needsRefresh(persp)) {
            needRefresh = true;
            break;
        }
        anc--;
    }
    if (!anc->computed[persp]) needRefresh = true;

    if (needRefresh || (cur - anc) > 4) {
        refreshViaFinny(pos, cur, persp);
        cur->computed[persp] = true;
        return;
    }

    for (AccEntry* step = anc + 1; step <= cur; ++step) {
        applyDelta(pos, persp, (step - 1)->acc[persp], step->acc[persp], step->dp);
        step->computed[persp] = true;
    }
}

int evaluateAccRaw(const int16_t* accStm, const int16_t* accNstm, int pieceCount) {
    constexpr int HL = NNUEArch::HL;
    constexpr int QA = NNUEArch::QA;
    constexpr int QB = NNUEArch::QB;

    const int ob = NNUEFormat::outputBucket(NNUEArch::O_BUCKETS, pieceCount);
#ifdef __AVX2__
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa   = _mm256_set1_epi16(QA);

    if constexpr (NNUEArch::ACT_MODE == NNUEFormat::ACT_DEEP_RESIDUAL) {
        constexpr int P  = HL / 2;
        constexpr int H1 = 16;
        constexpr int H2 = 32;

        const int16_t* wSkipS = g_net.l1Weights + size_t(ob) * 2 * HL;
        const int16_t* wSkipN = wSkipS + HL;

        __m256i sumS0 = _mm256_setzero_si256();
        __m256i sumS1 = _mm256_setzero_si256();
        __m256i sumN0 = _mm256_setzero_si256();
        __m256i sumN1 = _mm256_setzero_si256();

        alignas(32) uint8_t pwU8[HL];

        // Single pass over accumulators: compute BOTH SCReLU skip dot, Pairwise uint8 features, AND branchless LUT NNZ list!
        alignas(16) uint16_t nnzIdx[HL / 4 + 8];
        int nnzCount = 0;
        for (int i = 0; i < P; i += 32) {
            __m256i uS0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accStm + i)), zero), qa);
            __m256i vS0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accStm + P + i)), zero), qa);
            __m256i uS1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accStm + i + 16)), zero), qa);
            __m256i vS1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accStm + P + i + 16)), zero), qa);

            sumS0 = _mm256_add_epi32(sumS0, _mm256_madd_epi16(_mm256_mullo_epi16(uS0, uS0), _mm256_load_si256(reinterpret_cast<const __m256i*>(wSkipS + i))));
            sumS1 = _mm256_add_epi32(sumS1, _mm256_madd_epi16(_mm256_mullo_epi16(vS0, vS0), _mm256_load_si256(reinterpret_cast<const __m256i*>(wSkipS + P + i))));
            sumS0 = _mm256_add_epi32(sumS0, _mm256_madd_epi16(_mm256_mullo_epi16(uS1, uS1), _mm256_load_si256(reinterpret_cast<const __m256i*>(wSkipS + i + 16))));
            sumS1 = _mm256_add_epi32(sumS1, _mm256_madd_epi16(_mm256_mullo_epi16(vS1, vS1), _mm256_load_si256(reinterpret_cast<const __m256i*>(wSkipS + P + i + 16))));

            __m256i pwS0 = _mm256_srli_epi16(_mm256_mullo_epi16(uS0, vS0), 8);
            __m256i pwS1 = _mm256_srli_epi16(_mm256_mullo_epi16(uS1, vS1), 8);
            __m256i pkS  = _mm256_permute4x64_epi64(_mm256_packus_epi16(pwS0, pwS1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(pwU8 + i), pkS);
            uint32_t mS = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(pkS, zero)))) ^ 0xFFu;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(nnzIdx + nnzCount),
                             _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(g_nnzLut[mS])),
                                           _mm_set1_epi16(int16_t(i >> 2))));
            nnzCount += __builtin_popcount(mS);

            __m256i uN0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accNstm + i)), zero), qa);
            __m256i vN0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accNstm + P + i)), zero), qa);
            __m256i uN1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accNstm + i + 16)), zero), qa);
            __m256i vN1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accNstm + P + i + 16)), zero), qa);

            sumN0 = _mm256_add_epi32(sumN0, _mm256_madd_epi16(_mm256_mullo_epi16(uN0, uN0), _mm256_load_si256(reinterpret_cast<const __m256i*>(wSkipN + i))));
            sumN1 = _mm256_add_epi32(sumN1, _mm256_madd_epi16(_mm256_mullo_epi16(vN0, vN0), _mm256_load_si256(reinterpret_cast<const __m256i*>(wSkipN + P + i))));
            sumN0 = _mm256_add_epi32(sumN0, _mm256_madd_epi16(_mm256_mullo_epi16(uN1, uN1), _mm256_load_si256(reinterpret_cast<const __m256i*>(wSkipN + i + 16))));
            sumN1 = _mm256_add_epi32(sumN1, _mm256_madd_epi16(_mm256_mullo_epi16(vN1, vN1), _mm256_load_si256(reinterpret_cast<const __m256i*>(wSkipN + P + i + 16))));

            __m256i pwN0 = _mm256_srli_epi16(_mm256_mullo_epi16(uN0, vN0), 8);
            __m256i pwN1 = _mm256_srli_epi16(_mm256_mullo_epi16(uN1, vN1), 8);
            __m256i pkN  = _mm256_permute4x64_epi64(_mm256_packus_epi16(pwN0, pwN1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(pwU8 + P + i), pkN);
            uint32_t mN = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(pkN, zero)))) ^ 0xFFu;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(nnzIdx + nnzCount),
                             _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(g_nnzLut[mN])),
                                           _mm_set1_epi16(int16_t((P + i) >> 2))));
            nnzCount += __builtin_popcount(mN);
        }

        // L1: Pairwise uint8[HL] -> z1[16] int32 using pre-extracted NNZ list (2x unrolled, zero random branches!)
        const int8_t*  w1 = g_net.deepW1 + size_t(ob) * HL * H1;
        const int32_t* b1 = g_net.deepB1 + size_t(ob) * H1;
        __m256i z1_0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + 0));
        __m256i z1_1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + 8));
        const __m256i ones16 = _mm256_set1_epi16(1);

        const uint32_t* pw32 = reinterpret_cast<const uint32_t*>(pwU8);
        int idx = 0;
        for (; idx + 1 < nnzCount; idx += 2) {
            int pA = nnzIdx[idx];
            int pB = nnzIdx[idx + 1];
            __m256i vxA = _mm256_set1_epi32(int32_t(pw32[pA]));
            __m256i vxB = _mm256_set1_epi32(int32_t(pw32[pB]));
            const __m256i* wpA = reinterpret_cast<const __m256i*>(w1 + size_t(pA) * H1 * 4);
            const __m256i* wpB = reinterpret_cast<const __m256i*>(w1 + size_t(pB) * H1 * 4);
            __m256i pA0 = _mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 0));
            __m256i pA1 = _mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 1));
            __m256i pB0 = _mm256_maddubs_epi16(vxB, _mm256_load_si256(wpB + 0));
            __m256i pB1 = _mm256_maddubs_epi16(vxB, _mm256_load_si256(wpB + 1));
            z1_0 = _mm256_add_epi32(z1_0, _mm256_add_epi32(_mm256_madd_epi16(pA0, ones16), _mm256_madd_epi16(pB0, ones16)));
            z1_1 = _mm256_add_epi32(z1_1, _mm256_add_epi32(_mm256_madd_epi16(pA1, ones16), _mm256_madd_epi16(pB1, ones16)));
        }
        if (idx < nnzCount) {
            int pA = nnzIdx[idx];
            __m256i vxA = _mm256_set1_epi32(int32_t(pw32[pA]));
            const __m256i* wpA = reinterpret_cast<const __m256i*>(w1 + size_t(pA) * H1 * 4);
            z1_0 = _mm256_add_epi32(z1_0, _mm256_madd_epi16(_mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 0)), ones16));
            z1_1 = _mm256_add_epi32(z1_1, _mm256_madd_epi16(_mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 1)), ones16));
        }

        // L1 SCReLU -> a1[16] uint8 via packed int16 (c1 in [0..127] => c1*c1 <= 16129, exact in int16!)
        const __m256i v127_16 = _mm256_set1_epi16(127);
        __m256i z1_16 = _mm256_permute4x64_epi64(
            _mm256_packs_epi32(_mm256_srai_epi32(z1_0, 6), _mm256_srai_epi32(z1_1, 6)),
            _MM_SHUFFLE(3, 1, 2, 0));
        __m256i c1_16 = _mm256_min_epi16(_mm256_max_epi16(z1_16, zero), v127_16);
        __m256i a1_16 = _mm256_srli_epi16(_mm256_mullo_epi16(c1_16, c1_16), 7);
        __m128i a1_8  = _mm_packus_epi16(_mm256_castsi256_si128(a1_16), _mm256_extracti128_si256(a1_16, 1));
        alignas(16) uint32_t a1U32[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(a1U32), a1_8);

        // L2: a1[16] uint8 -> z2[32] int32 (only 4 iterations!)
        const int8_t*  w2 = g_net.deepW2 + size_t(ob) * H1 * H2;
        const int32_t* b2 = g_net.deepB2 + size_t(ob) * H2;
        __m256i z2_0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + 0));
        __m256i z2_1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + 8));
        __m256i z2_2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + 16));
        __m256i z2_3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + 24));

        for (int j4 = 0; j4 < 4; ++j4) {
            uint32_t x4 = a1U32[j4];
            if (x4 == 0) continue;
            __m256i vx = _mm256_set1_epi32(int32_t(x4));
            const __m256i* wp = reinterpret_cast<const __m256i*>(w2 + size_t(j4) * H2 * 4);
            z2_0 = _mm256_add_epi32(z2_0, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256(wp + 0)), ones16));
            z2_1 = _mm256_add_epi32(z2_1, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256(wp + 1)), ones16));
            z2_2 = _mm256_add_epi32(z2_2, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256(wp + 2)), ones16));
            z2_3 = _mm256_add_epi32(z2_3, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256(wp + 3)), ones16));
        }

        // L2 SCReLU -> a2[32] int16 via packed int16 + L3 dot with int16 w3[32]
        __m256i z2_lo = _mm256_permute4x64_epi64(
            _mm256_packs_epi32(_mm256_srai_epi32(z2_0, 6), _mm256_srai_epi32(z2_1, 6)),
            _MM_SHUFFLE(3, 1, 2, 0));
        __m256i z2_hi = _mm256_permute4x64_epi64(
            _mm256_packs_epi32(_mm256_srai_epi32(z2_2, 6), _mm256_srai_epi32(z2_3, 6)),
            _MM_SHUFFLE(3, 1, 2, 0));
        __m256i c2_lo = _mm256_min_epi16(_mm256_max_epi16(z2_lo, zero), v127_16);
        __m256i c2_hi = _mm256_min_epi16(_mm256_max_epi16(z2_hi, zero), v127_16);
        __m256i a2_lo = _mm256_srli_epi16(_mm256_mullo_epi16(c2_lo, c2_lo), 7);
        __m256i a2_hi = _mm256_srli_epi16(_mm256_mullo_epi16(c2_hi, c2_hi), 7);

        const int16_t* w3 = g_net.deepW3 + size_t(ob) * H2;
        __m256i d3 = _mm256_add_epi32(
            _mm256_madd_epi16(a2_lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + 0))),
            _mm256_madd_epi16(a2_hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + 16))));

        int64_t skipTotal = int64_t(hsum_epi32(sumS0)) + int64_t(hsum_epi32(sumS1))
                          + int64_t(hsum_epi32(sumN0)) + int64_t(hsum_epi32(sumN1))
                          + int64_t(g_net.l1Biases[ob]) * QA;
        int64_t deepTotal = int64_t(hsum_epi32(d3)) + int64_t(g_net.deepB3[ob]);

        // Combine in 1/65536 precision before final scale multiply:
        // skipTotal / (QA^2 * QB) + deepTotal / (128 * 512)
        constexpr int64_t SKIP_DENOM = int64_t(QA) * QA * QB;
        constexpr int64_t DEEP_DENOM = 128LL * 512LL;
        int64_t skipFrac = (skipTotal * 65536LL) / SKIP_DENOM;
        int64_t comb = skipFrac + deepTotal; // both in units of 1/65536!
        return int((comb * int64_t(g_net.evalScale)) / DEEP_DENOM);
    } else if constexpr (NNUEArch::ACT_MODE == NNUEFormat::ACT_SCRELU) {
        const int16_t* wStm  = g_net.l1Weights + size_t(ob) * 2 * HL;
        const int16_t* wNstm = wStm + HL;
        __m256i sumS0 = _mm256_setzero_si256(), sumS1 = _mm256_setzero_si256();
        __m256i sumN0 = _mm256_setzero_si256(), sumN1 = _mm256_setzero_si256();

        for (int i = 0; i < HL; i += 32) {
            __m256i vs0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accStm + i)), zero), qa);
            __m256i vs1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accStm + i + 16)), zero), qa);
            __m256i vn0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accNstm + i)), zero), qa);
            __m256i vn1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accNstm + i + 16)), zero), qa);
            sumS0 = _mm256_add_epi32(sumS0, _mm256_madd_epi16(_mm256_mullo_epi16(vs0, vs0), _mm256_load_si256(reinterpret_cast<const __m256i*>(wStm + i))));
            sumS1 = _mm256_add_epi32(sumS1, _mm256_madd_epi16(_mm256_mullo_epi16(vs1, vs1), _mm256_load_si256(reinterpret_cast<const __m256i*>(wStm + i + 16))));
            sumN0 = _mm256_add_epi32(sumN0, _mm256_madd_epi16(_mm256_mullo_epi16(vn0, vn0), _mm256_load_si256(reinterpret_cast<const __m256i*>(wNstm + i))));
            sumN1 = _mm256_add_epi32(sumN1, _mm256_madd_epi16(_mm256_mullo_epi16(vn1, vn1), _mm256_load_si256(reinterpret_cast<const __m256i*>(wNstm + i + 16))));
        }
        int64_t total = int64_t(hsum_epi32(sumS0)) + int64_t(hsum_epi32(sumS1))
                      + int64_t(hsum_epi32(sumN0)) + int64_t(hsum_epi32(sumN1));
        int64_t num = (total + int64_t(g_net.l1Biases[ob]) * QA) * g_net.evalScale;
        return int(num / (int64_t(QA) * QA * QB));
    } else {
        constexpr int P = HL / 2;
        const int16_t* wStm  = g_net.l1Weights + size_t(ob) * 2 * P;
        const int16_t* wNstm = wStm + P;
        __m256i sumS = _mm256_setzero_si256();
        __m256i sumN = _mm256_setzero_si256();
        for (int i = 0; i < P; i += 16) {
            __m256i us = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accStm + i)), zero), qa);
            __m256i vs = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accStm + P + i)), zero), qa);
            __m256i un = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accNstm + i)), zero), qa);
            __m256i vn = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(accNstm + P + i)), zero), qa);
            sumS = _mm256_add_epi32(sumS, _mm256_madd_epi16(_mm256_mullo_epi16(us, vs), _mm256_load_si256(reinterpret_cast<const __m256i*>(wStm + i))));
            sumN = _mm256_add_epi32(sumN, _mm256_madd_epi16(_mm256_mullo_epi16(un, vn), _mm256_load_si256(reinterpret_cast<const __m256i*>(wNstm + i))));
        }
        int64_t total = int64_t(hsum_epi32(sumS)) + int64_t(hsum_epi32(sumN));
        int64_t num = (total + int64_t(g_net.l1Biases[ob]) * QA) * g_net.evalScale;
        return int(num / (int64_t(QA) * QA * QB));
    }
#else
    auto clampQA = [](int16_t x) -> int32_t {
        if (x < 0) return 0;
        if (x > QA) return QA;
        return x;
    };

    if constexpr (NNUEArch::ACT_MODE == NNUEFormat::ACT_DEEP_RESIDUAL) {
        constexpr int P  = HL / 2;
        constexpr int H1 = 16;
        constexpr int H2 = 32;

        const int16_t* wSkipS = g_net.l1Weights + size_t(ob) * 2 * HL;
        const int16_t* wSkipN = wSkipS + HL;

        int64_t skipSum = 0;
        uint8_t pwU8[HL];
        for (int i = 0; i < P; ++i) {
            int32_t uS = clampQA(accStm[i]);
            int32_t vS = clampQA(accStm[P + i]);
            skipSum += int64_t(uS * uS) * wSkipS[i] + int64_t(vS * vS) * wSkipS[P + i];
            pwU8[i] = uint8_t((uS * vS) >> 8);

            int32_t uN = clampQA(accNstm[i]);
            int32_t vN = clampQA(accNstm[P + i]);
            skipSum += int64_t(uN * uN) * wSkipN[i] + int64_t(vN * vN) * wSkipN[P + i];
            pwU8[P + i] = uint8_t((uN * vN) >> 8);
        }

        const int8_t*  w1 = g_net.deepW1 + size_t(ob) * HL * H1;
        const int32_t* b1 = g_net.deepB1 + size_t(ob) * H1;
        int32_t z1[H1];
        for (int j = 0; j < H1; ++j) z1[j] = b1[j];
        for (int p = 0; p < HL / 4; ++p) {
            uint8_t x0 = pwU8[p * 4 + 0];
            uint8_t x1 = pwU8[p * 4 + 1];
            uint8_t x2 = pwU8[p * 4 + 2];
            uint8_t x3 = pwU8[p * 4 + 3];
            if ((x0 | x1 | x2 | x3) == 0) continue;
            const int8_t* wp = w1 + size_t(p) * H1 * 4;
            for (int j = 0; j < H1; ++j) {
                z1[j] += int32_t(x0) * wp[j * 4 + 0]
                       + int32_t(x1) * wp[j * 4 + 1]
                       + int32_t(x2) * wp[j * 4 + 2]
                       + int32_t(x3) * wp[j * 4 + 3];
            }
        }
        uint8_t a1[H1];
        for (int j = 0; j < H1; ++j) {
            int32_t c1 = z1[j] >> 6;
            if (c1 < 0) c1 = 0;
            else if (c1 > 127) c1 = 127;
            a1[j] = uint8_t((c1 * c1) >> 7);
        }

        const int8_t*  w2 = g_net.deepW2 + size_t(ob) * H1 * H2;
        const int32_t* b2 = g_net.deepB2 + size_t(ob) * H2;
        int32_t z2[H2];
        for (int k = 0; k < H2; ++k) z2[k] = b2[k];
        for (int j4 = 0; j4 < 4; ++j4) {
            uint8_t x0 = a1[j4 * 4 + 0];
            uint8_t x1 = a1[j4 * 4 + 1];
            uint8_t x2 = a1[j4 * 4 + 2];
            uint8_t x3 = a1[j4 * 4 + 3];
            if ((x0 | x1 | x2 | x3) == 0) continue;
            const int8_t* wp = w2 + size_t(j4) * H2 * 4;
            for (int k = 0; k < H2; ++k) {
                z2[k] += int32_t(x0) * wp[k * 4 + 0]
                       + int32_t(x1) * wp[k * 4 + 1]
                       + int32_t(x2) * wp[k * 4 + 2]
                       + int32_t(x3) * wp[k * 4 + 3];
            }
        }

        const int16_t* w3 = g_net.deepW3 + size_t(ob) * H2;
        int64_t deepSum = g_net.deepB3[ob];
        for (int k = 0; k < H2; ++k) {
            int32_t c2 = z2[k] >> 6;
            if (c2 < 0) c2 = 0;
            else if (c2 > 127) c2 = 127;
            int32_t a2 = (c2 * c2) >> 7;
            deepSum += int64_t(a2) * w3[k];
        }

        int64_t skipTotal = skipSum + int64_t(g_net.l1Biases[ob]) * QA;
        constexpr int64_t SKIP_DENOM = int64_t(QA) * QA * QB;
        constexpr int64_t DEEP_DENOM = 128LL * 512LL;
        int64_t skipFrac = (skipTotal * 65536LL) / SKIP_DENOM;
        int64_t comb = skipFrac + deepSum;
        return int((comb * int64_t(g_net.evalScale)) / DEEP_DENOM);
    } else if constexpr (NNUEArch::ACT_MODE == NNUEFormat::ACT_SCRELU) {
        const int16_t* wStm  = g_net.l1Weights + size_t(ob) * 2 * HL;
        const int16_t* wNstm = wStm + HL;
        int64_t total = 0;
        for (int i = 0; i < HL; ++i) {
            int32_t vs = clampQA(accStm[i]);
            int32_t vn = clampQA(accNstm[i]);
            total += int64_t(vs * vs) * wStm[i] + int64_t(vn * vn) * wNstm[i];
        }
        int64_t num = (total + int64_t(g_net.l1Biases[ob]) * QA) * g_net.evalScale;
        return int(num / (int64_t(QA) * QA * QB));
    } else {
        constexpr int P = HL / 2;
        const int16_t* wStm  = g_net.l1Weights + size_t(ob) * 2 * P;
        const int16_t* wNstm = wStm + P;
        int64_t total = 0;
        for (int i = 0; i < P; ++i) {
            total += int64_t(clampQA(accStm[i]) * clampQA(accStm[P + i])) * wStm[i]
                   + int64_t(clampQA(accNstm[i]) * clampQA(accNstm[P + i])) * wNstm[i];
        }
        int64_t num = (total + int64_t(g_net.l1Biases[ob]) * QA) * g_net.evalScale;
        return int(num / (int64_t(QA) * QA * QB));
    }
#endif
}

int Context::evaluate(const Position& pos, AccEntry* cur) {
    ensureUpdated(pos, cur, WHITE);
    ensureUpdated(pos, cur, BLACK);
    Color stm = pos.sideToMove;
    int pc = popcount(pos.occupied());
    int raw = evaluateAccRaw(cur->acc[stm], cur->acc[~stm], pc);
    return postScale(pos, raw);
}

int evaluateFreshRaw(const Position& pos) {
    constexpr int HL = NNUEArch::HL;
    alignas(64) int16_t acc[2][HL];

    for (int p = 0; p < 2; ++p) {
        std::memcpy(acc[p], g_net.ftBiases, HL * sizeof(int16_t));
        const int ksq = pos.kingSq(Color(p));
        const int perspKsq = (p == WHITE) ? ksq : (ksq ^ 56);
        const int hm = NNUEFormat::kingMirrorMask(perspKsq);
        const int kbBase = NNUEFormat::kingBucket(NNUEArch::K_BUCKETS, perspKsq) * 768;

        for (int c = 0; c < 2; ++c) {
            int relSide = (c == p) ? 0 : 1;
            for (int pt = 0; pt < 6; ++pt) {
                Bitboard bb = pos.colorBB[c] & pos.pieceBB[pt];
                int base = kbBase + (relSide * 6 + pt) * 64;
                while (bb) {
                    int sq = popLsb(bb);
                    int rsq = ((p == WHITE) ? sq : (sq ^ 56)) ^ hm;
                    const int16_t* w = g_net.ftWeights + size_t(base + rsq) * HL;
                    for (int i = 0; i < HL; ++i) {
                        acc[p][i] = int16_t(acc[p][i] + w[i]);
                    }
                }
            }
        }
    }

    Color stm = pos.sideToMove;
    int pc = popcount(pos.occupied());
    return evaluateAccRaw(acc[stm], acc[~stm], pc);
}

int evaluateFresh(const Position& pos) {
    return postScale(pos, evaluateFreshRaw(pos));
}

} // namespace NNUE
