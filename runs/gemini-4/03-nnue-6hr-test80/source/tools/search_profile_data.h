#pragma once

#include <cstdint>
#include <cstring>

// Zero-overhead when SEARCH_PROFILE is not defined; included only under -DSEARCH_PROFILE.
struct SearchProfileData {
    static constexpr int MAX_CORR_FEATS = 10; // pawn, ownNp, enemyNp, minor, major, cont1, kingPawn, contPair12, contPair24, contPair13

    uint64_t mainNodes = 0;
    uint64_t qNodes = 0;
    uint64_t ttProbes = 0;
    uint64_t ttHits = 0;
    uint64_t ttCutoffs = 0;
    uint64_t ttEvalHits = 0;
    uint64_t lazyQCut = 0;
    uint64_t lazyRfpCut = 0;
    uint64_t evalCalls = 0;
    uint64_t ecHits = 0;
    uint64_t pkMisses = 0;

    uint64_t rfpCut = 0;
    uint64_t razorCut = 0;
    uint64_t nmpTry = 0, nmpCut = 0, nmpVerifTry = 0, nmpVerifFail = 0;
    uint64_t pcTry = 0, pcCut = 0;
    uint64_t iirCnt = 0;

    uint64_t lmpPrune = 0, fpPrune = 0, hlpPrune = 0, seeQPrune = 0;
    uint64_t capFpPrune = 0, seeCapPrune = 0;
    uint64_t checkExt = 0, pawn7Ext = 0;
    uint64_t seTry = 0, seExt1 = 0, seExt2 = 0, seMultiCut = 0, seNegExt = 0;

    // LMR stats: [quiet: 0=cap, 1=quiet][cutNode: 0, 1]
    uint64_t lmrTry[2][2] = {};
    uint64_t lmrRes[2][2] = {};
    uint64_t lmrByRed[8] = {};
    uint64_t lmrResByRed[8] = {};
    uint64_t lmrDeeper = 0, lmrShallower = 0;

    // Beta-cutoff move-ordering stats
    // stage: 0=TT, 1=GOOD_CAP, 2=KILLER1, 3=KILLER2, 4=COUNTER, 5=QUIET, 6=BAD_CAP
    uint64_t cutStage[7] = {};
    uint64_t cutLegalIdx[16] = {}; // clamped 0..15 (legalCount - 1)
    uint64_t cutQuietRank[16] = {};

    // Correction history regression accumulators (exact / active nodes)
    uint64_t corrN = 0;
    double rawErrSq = 0.0;
    double rawErrAbs = 0.0;
    double curErrSq = 0.0;
    double curErrAbs = 0.0;
    double xtx[MAX_CORR_FEATS][MAX_CORR_FEATS] = {};
    double xty[MAX_CORR_FEATS] = {};
    double ySqSum = 0.0;

    // Separate stats for EXACT nodes only
    uint64_t corrExactN = 0;
    double exactRawSq = 0.0;
    double exactCurSq = 0.0;

    void reset() { std::memset(this, 0, sizeof(*this)); }

    void recordCorr(const double feats[MAX_CORR_FEATS], double rawErr, double curErr, bool isExact) {
        corrN++;
        rawErrSq  += rawErr * rawErr;
        rawErrAbs += (rawErr >= 0 ? rawErr : -rawErr);
        curErrSq  += curErr * curErr;
        curErrAbs += (curErr >= 0 ? curErr : -curErr);
        ySqSum    += rawErr * rawErr;
        for (int i = 0; i < MAX_CORR_FEATS; ++i) {
            xty[i] += feats[i] * rawErr;
            for (int j = i; j < MAX_CORR_FEATS; ++j) {
                xtx[i][j] += feats[i] * feats[j];
            }
        }
        if (isExact) {
            corrExactN++;
            exactRawSq += rawErr * rawErr;
            exactCurSq += curErr * curErr;
        }
    }
};

inline SearchProfileData g_searchProf;
