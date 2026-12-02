#pragma once

#include "types.h"
#include <cstdlib>
#include <cstring>
#include <algorithm>
#ifdef __linux__
#include <sys/mman.h>
#elif defined(_WIN32)
#include <malloc.h>
#endif

enum Bound : uint8_t {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = 3
};

struct TTEntry {
    uint16_t key16;
    uint16_t move;
    int16_t  score;
    int16_t  eval;
    uint8_t  depth;
    uint8_t  genBound; // [7..3]=gen (5 bits), [2]=ttPV, [1..0]=bound

    Bound bound() const { return Bound(genBound & 3); }
    bool ttPV() const { return (genBound & 4) != 0; }
    uint8_t gen() const { return genBound >> 3; }
};

struct TTBucket {
    TTEntry entries[3];
    uint16_t pad;
};
static_assert(sizeof(TTBucket) == 32);

class TranspositionTable {
public:
    TranspositionTable() { resize(64); }
    ~TranspositionTable() { freeTable(); }
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    void resize(size_t mb) {
        freeTable();
        mb = std::clamp<size_t>(mb, 1, 1024);
        size_t bytes = mb * 1024ULL * 1024ULL;
        bucketCount = bytes / sizeof(TTBucket);
        size_t allocBytes = bucketCount * sizeof(TTBucket);
        void* ptr = nullptr;
        size_t align = (allocBytes >= 2ULL * 1024ULL * 1024ULL) ? (2ULL * 1024ULL * 1024ULL) : 64ULL;
#ifdef _WIN32
        ptr = _aligned_malloc(allocBytes, align);
#else
        if (posix_memalign(&ptr, align, allocBytes) != 0 || !ptr) {
            ptr = std::malloc(allocBytes);
        }
#endif
#ifdef __linux__
#ifdef MADV_HUGEPAGE
        if (ptr && allocBytes >= 2ULL * 1024ULL * 1024ULL) {
            madvise(ptr, allocBytes, MADV_HUGEPAGE);
        }
#endif
#endif
        table = static_cast<TTBucket*>(ptr);
        if (table) {
            std::memset(table, 0, allocBytes);
        } else {
            bucketCount = 0;
        }
        generation = 0;
    }

    void clear() {
        if (table && bucketCount > 0) {
            std::memset(table, 0, bucketCount * sizeof(TTBucket));
        }
        generation = 0;
    }

    void newSearch() {
        generation = (generation + 1) & 31;
    }

    inline size_t index(Key key) const {
        return size_t((__uint128_t(key) * __uint128_t(bucketCount)) >> 64);
    }

    inline void prefetch(Key key) const {
        __builtin_prefetch(&table[index(key)]);
    }

    inline bool probe(Key key, TTEntry& out) const {
        uint16_t k16 = uint16_t(key);
        const TTBucket& b = table[index(key)];
        for (int i = 0; i < 3; ++i) {
            if (b.entries[i].key16 == k16 && b.entries[i].bound() != BOUND_NONE) {
                out = b.entries[i];
                return true;
            }
        }
        return false;
    }

    inline void store(Key key, Move move, int score, int eval, int depth, Bound bound, bool ttPV) {
        uint16_t k16 = uint16_t(key);
        TTBucket& b = table[index(key)];
        TTEntry* replace = &b.entries[0];

        int worstScore = 1000000;
        for (int i = 0; i < 3; ++i) {
            TTEntry& e = b.entries[i];
            if (e.bound() == BOUND_NONE || e.key16 == k16) {
                replace = &e;
                break;
            }
            int ageDiff = (32 + generation - e.gen()) & 31;
            int val = int(e.depth) - ageDiff * 2
                    + (e.bound() == BOUND_EXACT ? 2 : 0)
                    + (e.ttPV() ? 2 : 0);
            if (val < worstScore) {
                worstScore = val;
                replace = &e;
            }
        }

        // Don't overwrite a same-key deeper exact/bound entry with a much shallower non-exact entry
        if (replace->key16 == k16 && replace->bound() != BOUND_NONE) {
            if (move == MOVE_NONE) move = replace->move;
            if (bound != BOUND_EXACT && depth + 3 + (replace->ttPV() ? 2 : 0) < int(replace->depth) && replace->gen() == generation) {
                return;
            }
        }

        replace->key16 = k16;
        replace->move = move;
        replace->score = int16_t(score);
        replace->eval = int16_t(eval);
        replace->depth = uint8_t(std::clamp(depth, 0, 255));
        replace->genBound = uint8_t((generation << 3) | (ttPV ? 4 : 0) | uint8_t(bound));
    }

    int hashfull() const {
        if (!table || bucketCount == 0) return 0;
        size_t sample = std::min<size_t>(1000, bucketCount);
        int used = 0;
        for (size_t i = 0; i < sample; ++i) {
            for (int j = 0; j < 3; ++j) {
                const TTEntry& e = table[i].entries[j];
                if (e.bound() != BOUND_NONE && e.gen() == generation) used++;
            }
        }
        return (used * 1000) / int(sample * 3);
    }

    static inline int scoreToTT(int score, int ply) {
        if (score >= SCORE_MATE_IN_MAX_PLY) return score + ply;
        if (score <= -SCORE_MATE_IN_MAX_PLY) return score - ply;
        return score;
    }

    static inline int scoreFromTT(int score, int ply) {
        if (score >= SCORE_MATE_IN_MAX_PLY) return score - ply;
        if (score <= -SCORE_MATE_IN_MAX_PLY) return score + ply;
        return score;
    }

private:
    void freeTable() {
        if (table) {
#ifdef _WIN32
            _aligned_free(table);
#else
            std::free(table);
#endif
            table = nullptr;
            bucketCount = 0;
        }
    }

    TTBucket* table = nullptr;
    size_t bucketCount = 0;
    uint8_t generation = 0;
};
