#pragma once

#include <string>
#include <iostream>

// SPSA-tuned search parameters (iters=60 games=1440 nodes=35000 tailavg=24)

namespace SearchParams {

#ifdef TUNING_OPTIONS
#define SP_VAR inline int
#else
#define SP_VAR constexpr int
#endif

SP_VAR rfpMult         = 71;
SP_VAR rfpImpr         = 53;
SP_VAR rfpOpp          = 18;
SP_VAR razorBase       = 166;
SP_VAR razorMult       = 192;
SP_VAR nmpEvalDiv      = 183;
SP_VAR nmpStaticMult   = 23;
SP_VAR pcMargin        = 191;
SP_VAR pcImpr          = 43;
SP_VAR fpBase          = 122;
SP_VAR fpMult          = 88;
SP_VAR hlpMult         = 2075;
SP_VAR seeQuietMult    = 19;
SP_VAR seeCapMult      = 93;
SP_VAR lmrBase         = 687;
SP_VAR lmrDiv          = 2242;
SP_VAR lmrHistDiv      = 7648;
SP_VAR lmrCapHistDiv   = 5558;
SP_VAR seMargin        = 22;
SP_VAR seDoubleMargin  = 34;
SP_VAR corrPawnW       = 100;
SP_VAR corrOwnNpW      = 76;
SP_VAR corrEnemyNpW    = 64;
SP_VAR corrMinorW      = 112;
SP_VAR corrMajorW      = 80;
SP_VAR corrCont1W      = 44;
SP_VAR corrContPairW   = 160;
SP_VAR qDeltaMargin    = 232;
SP_VAR capFpBase       = 201;
SP_VAR capFpMult       = 110;
SP_VAR aspDelta        = 16;

#undef SP_VAR

#ifdef TUNING_OPTIONS
inline void printOptions() {
    auto p = [](const char* n, int v) {
        std::cout << "option name " << n << " type spin default " << v << " min -100000 max 100000\n";
    };
    p("rfpMult", rfpMult);
    p("rfpImpr", rfpImpr);
    p("rfpOpp", rfpOpp);
    p("razorBase", razorBase);
    p("razorMult", razorMult);
    p("nmpEvalDiv", nmpEvalDiv);
    p("nmpStaticMult", nmpStaticMult);
    p("pcMargin", pcMargin);
    p("pcImpr", pcImpr);
    p("fpBase", fpBase);
    p("fpMult", fpMult);
    p("hlpMult", hlpMult);
    p("seeQuietMult", seeQuietMult);
    p("seeCapMult", seeCapMult);
    p("lmrBase", lmrBase);
    p("lmrDiv", lmrDiv);
    p("lmrHistDiv", lmrHistDiv);
    p("lmrCapHistDiv", lmrCapHistDiv);
    p("seMargin", seMargin);
    p("seDoubleMargin", seDoubleMargin);
    p("corrPawnW", corrPawnW);
    p("corrOwnNpW", corrOwnNpW);
    p("corrEnemyNpW", corrEnemyNpW);
    p("corrMinorW", corrMinorW);
    p("corrMajorW", corrMajorW);
    p("corrCont1W", corrCont1W);
    p("corrContPairW", corrContPairW);
    p("qDeltaMargin", qDeltaMargin);
    p("capFpBase", capFpBase);
    p("capFpMult", capFpMult);
    p("aspDelta", aspDelta);
}

inline bool setParam(const std::string& lname, int val) {
    if (lname == "rfpmult") { rfpMult = val; return true; }
    if (lname == "rfpimpr") { rfpImpr = val; return true; }
    if (lname == "rfpopp") { rfpOpp = val; return true; }
    if (lname == "razorbase") { razorBase = val; return true; }
    if (lname == "razormult") { razorMult = val; return true; }
    if (lname == "nmpevaldiv") { nmpEvalDiv = val; return true; }
    if (lname == "nmpstaticmult") { nmpStaticMult = val; return true; }
    if (lname == "pcmargin") { pcMargin = val; return true; }
    if (lname == "pcimpr") { pcImpr = val; return true; }
    if (lname == "fpbase") { fpBase = val; return true; }
    if (lname == "fpmult") { fpMult = val; return true; }
    if (lname == "hlpmult") { hlpMult = val; return true; }
    if (lname == "seequietmult") { seeQuietMult = val; return true; }
    if (lname == "seecapmult") { seeCapMult = val; return true; }
    if (lname == "lmrbase") { lmrBase = val; return true; }
    if (lname == "lmrdiv") { lmrDiv = val; return true; }
    if (lname == "lmrhistdiv") { lmrHistDiv = val; return true; }
    if (lname == "lmrcaphistdiv") { lmrCapHistDiv = val; return true; }
    if (lname == "semargin") { seMargin = val; return true; }
    if (lname == "sedoublemargin") { seDoubleMargin = val; return true; }
    if (lname == "corrpawnw") { corrPawnW = val; return true; }
    if (lname == "corrownnpw") { corrOwnNpW = val; return true; }
    if (lname == "correnemynpw") { corrEnemyNpW = val; return true; }
    if (lname == "corrminorw") { corrMinorW = val; return true; }
    if (lname == "corrmajorw") { corrMajorW = val; return true; }
    if (lname == "corrcont1w") { corrCont1W = val; return true; }
    if (lname == "corrcontpairw") { corrContPairW = val; return true; }
    if (lname == "qdeltamargin") { qDeltaMargin = val; return true; }
    if (lname == "capfpbase") { capFpBase = val; return true; }
    if (lname == "capfpmult") { capFpMult = val; return true; }
    if (lname == "aspdelta") { aspDelta = val; return true; }
    return false;
}
#endif

} // namespace SearchParams
