#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../nnue.h"
#include <immintrin.h>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>
#include <cstring>

// 256-entry branchless NNZ lookup table (8 uint16 offsets per 8-bit mask)
alignas(64) static uint16_t NNZ_LUT[256][8];
static void initLut() {
    for (int m = 0; m < 256; ++m) {
        int c = 0;
        for (int b = 0; b < 8; ++b) if (m & (1 << b)) NNZ_LUT[m][c++] = uint16_t(b);
        while (c < 8) NNZ_LUT[m][c++] = 0;
    }
}

static inline int32_t hsum32(__m256i v) {
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1,0,3,2)));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtsi128_si32(s1);
}

static int evalBranchlessL1(const int16_t* accStm, const int16_t* accNstm, int ob) {
    constexpr int HL = NNUEArch::HL, P = HL/2, QA = NNUEArch::QA, QB = NNUEArch::QB, H1 = 16, H2 = 32;
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA), ones16 = _mm256_set1_epi16(1);
    const int16_t* wSkipS = NNUE::g_net.l1Weights + size_t(ob) * 2 * HL;
    const int16_t* wSkipN = wSkipS + HL;
    __m256i sumS0 = zero, sumS1 = zero, sumN0 = zero, sumN1 = zero;
    alignas(32) uint8_t pwU8[HL];
    for (int i = 0; i < P; i += 32) {
        __m256i uS0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accStm + i)), zero), qa);
        __m256i vS0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accStm + P + i)), zero), qa);
        __m256i uS1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accStm + i + 16)), zero), qa);
        __m256i vS1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accStm + P + i + 16)), zero), qa);
        sumS0 = _mm256_add_epi32(sumS0, _mm256_madd_epi16(_mm256_mullo_epi16(uS0, uS0), _mm256_load_si256((const __m256i*)(wSkipS + i))));
        sumS1 = _mm256_add_epi32(sumS1, _mm256_madd_epi16(_mm256_mullo_epi16(vS0, vS0), _mm256_load_si256((const __m256i*)(wSkipS + P + i))));
        sumS0 = _mm256_add_epi32(sumS0, _mm256_madd_epi16(_mm256_mullo_epi16(uS1, uS1), _mm256_load_si256((const __m256i*)(wSkipS + i + 16))));
        sumS1 = _mm256_add_epi32(sumS1, _mm256_madd_epi16(_mm256_mullo_epi16(vS1, vS1), _mm256_load_si256((const __m256i*)(wSkipS + P + i + 16))));
        __m256i pkS = _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(uS0, vS0), 8), _mm256_srli_epi16(_mm256_mullo_epi16(uS1, vS1), 8)), _MM_SHUFFLE(3,1,2,0));
        _mm256_store_si256((__m256i*)(pwU8 + i), pkS);

        __m256i uN0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accNstm + i)), zero), qa);
        __m256i vN0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accNstm + P + i)), zero), qa);
        __m256i uN1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accNstm + i + 16)), zero), qa);
        __m256i vN1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accNstm + P + i + 16)), zero), qa);
        sumN0 = _mm256_add_epi32(sumN0, _mm256_madd_epi16(_mm256_mullo_epi16(uN0, uN0), _mm256_load_si256((const __m256i*)(wSkipN + i))));
        sumN1 = _mm256_add_epi32(sumN1, _mm256_madd_epi16(_mm256_mullo_epi16(vN0, vN0), _mm256_load_si256((const __m256i*)(wSkipN + P + i))));
        sumN0 = _mm256_add_epi32(sumN0, _mm256_madd_epi16(_mm256_mullo_epi16(uN1, uN1), _mm256_load_si256((const __m256i*)(wSkipN + i + 16))));
        sumN1 = _mm256_add_epi32(sumN1, _mm256_madd_epi16(_mm256_mullo_epi16(vN1, vN1), _mm256_load_si256((const __m256i*)(wSkipN + P + i + 16))));
        __m256i pkN = _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(uN0, vN0), 8), _mm256_srli_epi16(_mm256_mullo_epi16(uN1, vN1), 8)), _MM_SHUFFLE(3,1,2,0));
        _mm256_store_si256((__m256i*)(pwU8 + P + i), pkN);
    }
    const int8_t* w1 = NNUE::g_net.deepW1 + size_t(ob) * HL * H1;
    const int32_t* b1 = NNUE::g_net.deepB1 + size_t(ob) * H1;
    __m256i z1_0 = _mm256_load_si256((const __m256i*)(b1 + 0));
    __m256i z1_1 = _mm256_load_si256((const __m256i*)(b1 + 8));
    const uint32_t* pw32 = (const uint32_t*)pwU8;
    for (int p4 = 0; p4 < HL / 4; p4 += 2) {
        __m256i vxA = _mm256_set1_epi32(int32_t(pw32[p4]));
        __m256i vxB = _mm256_set1_epi32(int32_t(pw32[p4 + 1]));
        const __m256i* wpA = (const __m256i*)(w1 + size_t(p4) * 64);
        const __m256i* wpB = wpA + 2;
        z1_0 = _mm256_add_epi32(z1_0, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 0)), ones16),
                                                       _mm256_madd_epi16(_mm256_maddubs_epi16(vxB, _mm256_load_si256(wpB + 0)), ones16)));
        z1_1 = _mm256_add_epi32(z1_1, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 1)), ones16),
                                                       _mm256_madd_epi16(_mm256_maddubs_epi16(vxB, _mm256_load_si256(wpB + 1)), ones16)));
    }
    return hsum32(z1_0) + hsum32(z1_1) + hsum32(sumS0) + hsum32(sumS1) + hsum32(sumN0) + hsum32(sumN1);
}

static int evalLutL1(const int16_t* accStm, const int16_t* accNstm, int ob, int& outNnz) {
    constexpr int HL = NNUEArch::HL, P = HL/2, QA = NNUEArch::QA, H1 = 16;
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA), ones16 = _mm256_set1_epi16(1);
    const int16_t* wSkipS = NNUE::g_net.l1Weights + size_t(ob) * 2 * HL;
    const int16_t* wSkipN = wSkipS + HL;
    __m256i sumS0 = zero, sumS1 = zero, sumN0 = zero, sumN1 = zero;
    alignas(32) uint8_t pwU8[HL];
    alignas(16) uint16_t nnzIdx[HL / 4 + 8];
    int nnzCount = 0;
    for (int i = 0; i < P; i += 32) {
        __m256i uS0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accStm + i)), zero), qa);
        __m256i vS0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accStm + P + i)), zero), qa);
        __m256i uS1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accStm + i + 16)), zero), qa);
        __m256i vS1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accStm + P + i + 16)), zero), qa);
        sumS0 = _mm256_add_epi32(sumS0, _mm256_madd_epi16(_mm256_mullo_epi16(uS0, uS0), _mm256_load_si256((const __m256i*)(wSkipS + i))));
        sumS1 = _mm256_add_epi32(sumS1, _mm256_madd_epi16(_mm256_mullo_epi16(vS0, vS0), _mm256_load_si256((const __m256i*)(wSkipS + P + i))));
        sumS0 = _mm256_add_epi32(sumS0, _mm256_madd_epi16(_mm256_mullo_epi16(uS1, uS1), _mm256_load_si256((const __m256i*)(wSkipS + i + 16))));
        sumS1 = _mm256_add_epi32(sumS1, _mm256_madd_epi16(_mm256_mullo_epi16(vS1, vS1), _mm256_load_si256((const __m256i*)(wSkipS + P + i + 16))));
        __m256i pkS = _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(uS0, vS0), 8), _mm256_srli_epi16(_mm256_mullo_epi16(uS1, vS1), 8)), _MM_SHUFFLE(3,1,2,0));
        _mm256_store_si256((__m256i*)(pwU8 + i), pkS);
        uint32_t mS = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(pkS, zero)))) ^ 0xFFu;
        _mm_storeu_si128((__m128i*)(nnzIdx + nnzCount), _mm_add_epi16(_mm_load_si128((const __m128i*)NNZ_LUT[mS]), _mm_set1_epi16(int16_t(i >> 2))));
        nnzCount += __builtin_popcount(mS);

        __m256i uN0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accNstm + i)), zero), qa);
        __m256i vN0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accNstm + P + i)), zero), qa);
        __m256i uN1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accNstm + i + 16)), zero), qa);
        __m256i vN1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(accNstm + P + i + 16)), zero), qa);
        sumN0 = _mm256_add_epi32(sumN0, _mm256_madd_epi16(_mm256_mullo_epi16(uN0, uN0), _mm256_load_si256((const __m256i*)(wSkipN + i))));
        sumN1 = _mm256_add_epi32(sumN1, _mm256_madd_epi16(_mm256_mullo_epi16(vN0, vN0), _mm256_load_si256((const __m256i*)(wSkipN + P + i))));
        sumN0 = _mm256_add_epi32(sumN0, _mm256_madd_epi16(_mm256_mullo_epi16(uN1, uN1), _mm256_load_si256((const __m256i*)(wSkipN + i + 16))));
        sumN1 = _mm256_add_epi32(sumN1, _mm256_madd_epi16(_mm256_mullo_epi16(vN1, vN1), _mm256_load_si256((const __m256i*)(wSkipN + P + i + 16))));
        __m256i pkN = _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(uN0, vN0), 8), _mm256_srli_epi16(_mm256_mullo_epi16(uN1, vN1), 8)), _MM_SHUFFLE(3,1,2,0));
        _mm256_store_si256((__m256i*)(pwU8 + P + i), pkN);
        uint32_t mN = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(pkN, zero)))) ^ 0xFFu;
        _mm_storeu_si128((__m128i*)(nnzIdx + nnzCount), _mm_add_epi16(_mm_load_si128((const __m128i*)NNZ_LUT[mN]), _mm_set1_epi16(int16_t((P + i) >> 2))));
        nnzCount += __builtin_popcount(mN);
    }
    outNnz = nnzCount;
    const int8_t* w1 = NNUE::g_net.deepW1 + size_t(ob) * HL * H1;
    const int32_t* b1 = NNUE::g_net.deepB1 + size_t(ob) * H1;
    __m256i z1_0 = _mm256_load_si256((const __m256i*)(b1 + 0));
    __m256i z1_1 = _mm256_load_si256((const __m256i*)(b1 + 8));
    const uint32_t* pw32 = (const uint32_t*)pwU8;
    int idx = 0;
    for (; idx + 1 < nnzCount; idx += 2) {
        int pA = nnzIdx[idx], pB = nnzIdx[idx + 1];
        __m256i vxA = _mm256_set1_epi32(int32_t(pw32[pA]));
        __m256i vxB = _mm256_set1_epi32(int32_t(pw32[pB]));
        const __m256i* wpA = (const __m256i*)(w1 + size_t(pA) * 64);
        const __m256i* wpB = (const __m256i*)(w1 + size_t(pB) * 64);
        z1_0 = _mm256_add_epi32(z1_0, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 0)), ones16),
                                                       _mm256_madd_epi16(_mm256_maddubs_epi16(vxB, _mm256_load_si256(wpB + 0)), ones16)));
        z1_1 = _mm256_add_epi32(z1_1, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 1)), ones16),
                                                       _mm256_madd_epi16(_mm256_maddubs_epi16(vxB, _mm256_load_si256(wpB + 1)), ones16)));
    }
    if (idx < nnzCount) {
        int pA = nnzIdx[idx];
        __m256i vxA = _mm256_set1_epi32(int32_t(pw32[pA]));
        const __m256i* wpA = (const __m256i*)(w1 + size_t(pA) * 64);
        z1_0 = _mm256_add_epi32(z1_0, _mm256_madd_epi16(_mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 0)), ones16));
        z1_1 = _mm256_add_epi32(z1_1, _mm256_madd_epi16(_mm256_maddubs_epi16(vxA, _mm256_load_si256(wpA + 1)), ones16));
    }
    return hsum32(z1_0) + hsum32(z1_1) + hsum32(sumS0) + hsum32(sumS1) + hsum32(sumN0) + hsum32(sumN1);
}

int main() {
    Attacks::init(); Zobrist::init(); initLut(); NNUE::init();
    std::ifstream in("resources/datasets/quiet-labeled.epd");
    std::vector<NNUE::AccEntry> accs(1000);
    std::vector<int> obs(1000);
    NNUE::Context ctx;
    std::string line;
    int n = 0;
    while (std::getline(in, line) && n < 1000) {
        Position pos; if (!pos.setFen(line.substr(0, line.find("c9")))) continue;
        ctx.resetRoot(pos);
        accs[n] = *ctx.root();
        obs[n] = NNUEFormat::outputBucket(8, popcount(pos.occupied()));
        n++;
    }
    constexpr int REPS = 2000;
    int64_t sink1 = 0, sink2 = 0, nnzSum = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r)
        for (int i = 0; i < n; ++i) sink1 += evalBranchlessL1(accs[i].acc[0], accs[i].acc[1], obs[i]);
    double s1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r)
        for (int i = 0; i < n; ++i) { int nz=0; sink2 += evalLutL1(accs[i].acc[0], accs[i].acc[1], obs[i], nz); nnzSum += nz; }
    double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::cout << "Match=" << (sink1 == sink2) << " AvgNNZ=" << (double(nnzSum)/(REPS*n)) << "/128\n"
              << "Branchless L1: " << (s1*1e9/(REPS*n)) << " ns/eval (" << (REPS*n/s1/1e6) << " MEvals/s)\n"
              << "LUT-NNZ L1:    " << (s2*1e9/(REPS*n)) << " ns/eval (" << (REPS*n/s2/1e6) << " MEvals/s)\n";
    return 0;
}
