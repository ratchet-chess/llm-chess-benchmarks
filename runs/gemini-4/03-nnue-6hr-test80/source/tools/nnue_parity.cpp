// Mandatory Incremental-vs-Fresh NNUE Accumulator Parity Gate
// Verifies 0 evaluation diffs AND 0 int16 accumulator diffs between:
//   - Lazy incremental accumulator updates + Finny Table refreshes across make/unmake,
//     captures, castling, en-passant, promotions, capture-promotions, king bucket/mirror
//     transitions, multi-ply lazy skipping, and null moves
//   - Fresh-from-board full accumulator computation (`NNUE::evaluateFresh`)

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../movegen.h"
#include "../nnue.h"
#include "../eval.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct Stats {
    uint64_t evalChecked = 0;
    uint64_t diffs       = 0;
    uint64_t accDiffs    = 0;
    uint64_t quiets      = 0;
    uint64_t captures    = 0;
    uint64_t epMoves     = 0;
    uint64_t castles     = 0;
    uint64_t promos      = 0;
    uint64_t capPromos   = 0;
    uint64_t kingRefresh = 0;
    uint64_t nullMoves   = 0;
    uint64_t lazySkips   = 0;
};

static void verifyExact(const Position& pos, NNUE::Context& ctx, NNUE::AccEntry* acc,
                        Stats& st, const char* tag) {
    int incEval   = ctx.evaluate(pos, acc);
    int freshEval = NNUE::evaluateFresh(pos);
    st.evalChecked++;

    if (incEval != freshEval) {
        if (st.diffs < 10) {
            std::cerr << "EVAL DIFF [" << tag << "]: inc=" << incEval
                      << " fresh=" << freshEval << " fen=" << pos.toFen() << "\n";
        }
        st.diffs++;
    }

    // Also verify every single int16 accumulator element for both perspectives!
    constexpr int HL = NNUEArch::HL;
    alignas(64) int16_t ref[2][HL];
    for (int p = 0; p < 2; ++p) {
        std::memcpy(ref[p], NNUE::g_net.ftBiases, HL * sizeof(int16_t));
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
                    const int16_t* w = NNUE::g_net.ftWeights + size_t(base + rsq) * HL;
                    for (int i = 0; i < HL; ++i) ref[p][i] = int16_t(ref[p][i] + w[i]);
                }
            }
        }
        if (std::memcmp(ref[p], acc->acc[p], HL * sizeof(int16_t)) != 0) {
            if (st.accDiffs < 10) {
                std::cerr << "ACC DIFF [" << tag << "] persp=" << p
                          << " fen=" << pos.toFen() << "\n";
            }
            st.accDiffs++;
        }
    }
}

static void walkTree(Position& pos, NNUE::Context& ctx, NNUE::AccEntry* acc,
                     int depth, int ply, std::mt19937_64& rng, Stats& st, bool allowLazySkip) {
    // Randomly skip intermediate evaluations to thoroughly exercise multi-ply lazy walk-back & Finny refresh!
    bool doEval = (depth == 0) || !allowLazySkip || ((rng() & 1) == 0);
    if (doEval) {
        verifyExact(pos, ctx, acc, st, "tree");
    } else {
        st.lazySkips++;
    }

    if (depth == 0) return;

    // Exercise null move transitions when not in check
    if (!pos.inCheck() && ply < 6 && (rng() & 3) == 0) {
        UndoInfo nu;
        pos.makeNullMove(nu);
        st.nullMoves++;
        verifyExact(pos, ctx, acc, st, "null");
        // Also make a real move after a null move!
        MoveList nml;
        MoveGen::generateAll(pos, nml);
        for (Move nm : nml) {
            if (!pos.isLegal(nm)) continue;
            NNUE::AccEntry* childAcc = acc + 1;
            NNUE::recordDirtyMove(pos, nm, childAcc);
            UndoInfo u2;
            pos.makeMove(nm, u2);
            verifyExact(pos, ctx, childAcc, st, "after_null");
            pos.unmakeMove(nm, u2);
            break;
        }
        pos.unmakeNullMove(nu);
    }

    MoveList ml;
    MoveGen::generateAll(pos, ml);
    UndoInfo u;
    for (Move m : ml) {
        if (!pos.isLegal(m)) continue;

        uint16_t flag = moveFlag(m);
        if (flag == MF_EP) st.epMoves++;
        else if (flag == MF_KCASTLE || flag == MF_QCASTLE) st.castles++;
        else if (isPromotion(m) && isCapture(m)) st.capPromos++;
        else if (isPromotion(m)) st.promos++;
        else if (isCapture(m)) st.captures++;
        else st.quiets++;

        NNUE::AccEntry* childAcc = acc + 1;
        NNUE::recordDirtyMove(pos, m, childAcc);
        if (childAcc->dp.needsRefresh(WHITE) || childAcc->dp.needsRefresh(BLACK)) {
            st.kingRefresh++;
        }

        pos.makeMove(m, u);
        walkTree(pos, ctx, childAcc, depth - 1, ply + 1, rng, st, allowLazySkip);
        pos.unmakeMove(m, u);
    }
}

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();
    Eval::init();

    if (argc >= 2) {
        if (!NNUE::loadFromFile(argv[1])) {
            std::cerr << "Failed to load weights from: " << argv[1] << "\n";
            return 1;
        }
    }

    NNUE::Context ctx;
    std::mt19937_64 rng(20261201ULL);
    Stats st;

    // 1. High-coverage special-move FENs walked to full depth 3 (including king mirror/bucket flips, EP, castle, promos)
    static const char* SPECIAL_FENS[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r3k2r/pp2pPpp/8/3pP3/3pP3/8/PP2PpPP/R3K2R w KQkq d6 0 1",
        "r3k2r/pp2pPpp/8/3pP3/3pP3/8/PP2PpPP/R3K2R b KQkq e3 0 1",
        "4k3/1P4P1/8/3pP3/3p4/8/1p4p1/3QK3 w - d6 0 1",
        "3rk3/2P1P3/8/8/8/8/2p1p3/3RK3 w - - 0 1"
    };

    for (const char* fen : SPECIAL_FENS) {
        Position pos;
        if (!pos.setFen(fen)) continue;
        ctx.resetRoot(pos);
        walkTree(pos, ctx, ctx.root(), 3, 0, rng, st, true);
    }

    // 2. All 126 perft.epd positions walked to depth 2 with lazy skipping
    {
        std::ifstream pf("resources/perft/perft.epd");
        std::string line;
        while (std::getline(pf, line)) {
            if (line.empty()) continue;
            size_t semi = line.find(';');
            std::string fen = (semi == std::string::npos) ? line : line.substr(0, semi);
            Position pos;
            if (!pos.setFen(fen)) continue;
            ctx.resetRoot(pos);
            walkTree(pos, ctx, ctx.root(), 2, 0, rng, st, true);
        }
    }

    // 3. 5,000+ positions from quiet-labeled.epd with 5-ply random move/null-move chains (with lazy skipping!)
    {
        std::ifstream qf("resources/datasets/quiet-labeled.epd");
        std::string line;
        int count = 0;
        while (std::getline(qf, line) && count < 5500) {
            if (line.empty()) continue;
            size_t c9 = line.find("c9");
            std::string fen = (c9 == std::string::npos) ? line : line.substr(0, c9);
            Position pos;
            if (!pos.setFen(fen)) continue;
            count++;

            ctx.resetRoot(pos);
            verifyExact(pos, ctx, ctx.root(), st, "ql_root");

            // Play a random 6-ply line with lazy skipping & null moves, then unwind!
            NNUE::AccEntry* cur = ctx.root();
            Move played[6];
            UndoInfo undos[6];
            bool isNull[6] = {};
            int len = 0;

            for (int ply = 0; ply < 6; ++ply) {
                if (!pos.inCheck() && (rng() & 7) == 0) {
                    isNull[len] = true;
                    pos.makeNullMove(undos[len]);
                    st.nullMoves++;
                    len++;
                    if ((rng() & 1) == 0) verifyExact(pos, ctx, cur, st, "ql_null");
                    continue;
                }
                MoveList ml;
                MoveGen::generateAll(pos, ml);
                Move legal[MAX_MOVES];
                int nLeg = 0;
                for (Move m : ml) if (pos.isLegal(m)) legal[nLeg++] = m;
                if (nLeg == 0) break;
                Move m = legal[rng() % nLeg];

                uint16_t flag = moveFlag(m);
                if (flag == MF_EP) st.epMoves++;
                else if (flag == MF_KCASTLE || flag == MF_QCASTLE) st.castles++;
                else if (isPromotion(m) && isCapture(m)) st.capPromos++;
                else if (isPromotion(m)) st.promos++;
                else if (isCapture(m)) st.captures++;
                else st.quiets++;

                NNUE::AccEntry* nxt = cur + 1;
                NNUE::recordDirtyMove(pos, m, nxt);
                if (nxt->dp.needsRefresh(WHITE) || nxt->dp.needsRefresh(BLACK)) st.kingRefresh++;
                isNull[len] = false;
                played[len] = m;
                pos.makeMove(m, undos[len]);
                cur = nxt;
                len++;

                // Randomly skip intermediate evals (force 2-5 ply lazy chains!)
                if (ply == 5 || (rng() & 2) == 0) {
                    verifyExact(pos, ctx, cur, st, "ql_chain");
                } else {
                    st.lazySkips++;
                }
            }
            for (int k = len - 1; k >= 0; --k) {
                if (isNull[k]) {
                    pos.unmakeNullMove(undos[k]);
                } else {
                    pos.unmakeMove(played[k], undos[k]);
                    cur--;
                }
            }
        }
    }

    const char* actName = (NNUEArch::ACT_MODE == NNUEFormat::ACT_SCRELU) ? "SCReLU"
                        : (NNUEArch::ACT_MODE == NNUEFormat::ACT_PAIRWISE) ? "Pairwise"
                        : "DeepResidual";
    std::cout << "=== NNUE Incremental-vs-Fresh Accumulator Parity Gate ===\n"
              << "  Arch: (768x" << NNUEArch::K_BUCKETS << " -> " << NNUEArch::HL << ")x2 -> 1x"
              << NNUEArch::O_BUCKETS << " | Act=" << actName
              << " | QA=" << NNUEArch::QA << " QB=" << NNUEArch::QB << "\n"
              << "  Evaluations checked: " << st.evalChecked << "\n"
              << "  Moves exercised:     quiet=" << st.quiets << " cap=" << st.captures
              << " ep=" << st.epMoves << " castle=" << st.castles
              << " promo=" << st.promos << " capPromo=" << st.capPromos
              << " kingRefresh=" << st.kingRefresh << " null=" << st.nullMoves
              << " lazySkips=" << st.lazySkips << "\n"
              << "  Eval diffs:          " << st.diffs << "\n"
              << "  Accumulator diffs:   " << st.accDiffs << "\n";

    if (st.diffs == 0 && st.accDiffs == 0) {
        std::cout << "PASS: 0 incremental-vs-fresh evaluation & accumulator diffs!\n";
        return 0;
    }
    std::cerr << "FAIL: Parity mismatches detected!\n";
    return 1;
}
