// test80_loader.hpp: read the test80 .bullet files (32-byte BulletFormat records).
//
// Header-only, C++17, standard library only. Build with -pthread.
// The record layout and its perspective rules are in README.test80.txt.
//
//   test80::Stream train("resources/datasets/test80-train-100m.bullet");
//   std::vector<test80::BulletEntry> batch(16384);
//   train.next_batch(batch.data(), batch.size());
//   test80::PieceOnSquare pieces[32];
//   int n = test80::decode(batch[0], pieces);
//
//   auto val = test80::load_all("resources/datasets/test80-val-500k.bullet");
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace test80 {

// ===== Record =====

struct BulletEntry {
    uint64_t occ;      // occupied squares, side-to-move perspective (a1 = 0 .. h8 = 63)
    uint8_t  pcs[16];  // one 4-bit piece code per occupied square, in ascending square order
    int16_t  score;    // centipawns, side-to-move perspective
    uint8_t  result;   // side-to-move perspective: 0 = loss, 1 = draw, 2 = win
    uint8_t  ksq;      // side-to-move king square, side-to-move perspective
    uint8_t  opp_ksq;  // opponent king square, opponent perspective (sq ^ 56)
    uint8_t  extra[3]; // zero
};
static_assert(sizeof(BulletEntry) == 32, "BulletEntry must be 32 bytes");

enum PieceType : int { Pawn = 0, Knight = 1, Bishop = 2, Rook = 3, Queen = 4, King = 5 };

// One piece. side 0 is the side to move, side 1 the opponent; sq is in side-to-move perspective.
struct PieceOnSquare {
    int sq;
    int pt;
    int side;
};

// ===== Decoding =====

// Fills out[] with the record's pieces in ascending square order, and returns their count (at most 32).
inline int decode(const BulletEntry& e, PieceOnSquare out[32]) {
    uint64_t bb = e.occ;
    int n = 0;
    while (bb) {
        const int sq = __builtin_ctzll(bb);
        bb &= bb - 1;
        const int nib = (e.pcs[n >> 1] >> ((n & 1) << 2)) & 0xF;
        out[n++] = PieceOnSquare{sq, nib & 7, (nib >> 3) & 1};
    }
    return n;
}

// The game result as a target in [0, 1]: 0 loss, 0.5 draw, 1 win.
inline float result01(const BulletEntry& e) { return 0.5f * static_cast<float>(e.result); }

// Index of a piece among the 768 piece-square inputs, (side * 6 + pt) * 64 + sq, from the side to move.
inline int feature768_stm(const PieceOnSquare& p) { return (p.side * 6 + p.pt) * 64 + p.sq; }

// The same index from the opponent's perspective, with the board flipped vertically.
inline int feature768_opp(const PieceOnSquare& p) { return ((p.side ^ 1) * 6 + p.pt) * 64 + (p.sq ^ 56); }

// A FEN of the record. The side to move is shown as White, so a position with Black to move
// appears flipped and color-swapped. Castling rights, en passant and clocks are not stored: "- - 0 1".
inline std::string to_fen(const BulletEntry& e) {
    static const char kChars[2][7] = {"PNBRQK", "pnbrqk"};
    char board[64];
    std::fill(board, board + 64, '\0');
    PieceOnSquare pieces[32];
    const int n = decode(e, pieces);
    for (int i = 0; i < n; ++i) board[pieces[i].sq] = kChars[pieces[i].side][pieces[i].pt];
    std::string fen;
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            const char c = board[rank * 8 + file];
            if (!c) { ++empty; continue; }
            if (empty) { fen += static_cast<char>('0' + empty); empty = 0; }
            fen += c;
        }
        if (empty) fen += static_cast<char>('0' + empty);
        if (rank) fen += '/';
    }
    return fen + " w - - 0 1";
}

// ===== Files =====

// The number of records in a .bullet file. Throws if the file is unreadable or not a whole number of records.
inline uint64_t count_records(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("test80: cannot open " + path);
    const bool ok = std::fseek(f, 0, SEEK_END) == 0;
    const long bytes = ok ? std::ftell(f) : -1;
    std::fclose(f);
    if (bytes < 0) throw std::runtime_error("test80: cannot size " + path);
    if (bytes % sizeof(BulletEntry)) throw std::runtime_error("test80: size is not a multiple of 32 bytes: " + path);
    return static_cast<uint64_t>(bytes) / sizeof(BulletEntry);
}

// Reads up to limit records (0 = all) into memory. Suits the validation file; the training file is 3.2 GB.
inline std::vector<BulletEntry> load_all(const std::string& path, uint64_t limit = 0) {
    uint64_t n = count_records(path);
    if (limit && limit < n) n = limit;
    std::vector<BulletEntry> out(n);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("test80: cannot open " + path);
    const size_t got = n ? std::fread(out.data(), sizeof(BulletEntry), n, f) : 0;
    std::fclose(f);
    if (got != n) throw std::runtime_error("test80: short read in " + path);
    return out;
}

// ===== Streaming =====

// Streams a range of a .bullet file in fixed-size batches, endlessly, from a background reader thread.
// Two chunk buffers are held: memory is 2 * chunk_records * 32 bytes.
// At the end of the range it starts the next epoch from the range's first record.
// One thread calls next_batch(); the batch is a copy, so it stays valid after the next call.
class Stream {
public:
    struct Options {
        size_t chunk_records = size_t(1) << 20; // records per read; 1M records = 32 MB
        bool shuffle_chunks = false;            // shuffle the records inside each chunk
        uint64_t seed = 1;                      // shuffle seed; each epoch and chunk derives its own
        uint64_t first = 0;                     // first record of the range
        uint64_t count = 0;                     // records in the range; 0 = to the end of the file
    };

    explicit Stream(const std::string& path) : Stream(path, Options()) {}

    Stream(const std::string& path, const Options& opt) : opt_(opt) {
        const uint64_t total = count_records(path);
        if (opt_.chunk_records == 0) throw std::runtime_error("test80: chunk_records must be positive");
        if (opt_.first >= total) throw std::runtime_error("test80: range starts past the end of " + path);
        end_ = opt_.count ? opt_.first + opt_.count : total;
        if (end_ > total) throw std::runtime_error("test80: range ends past the end of " + path);
        file_ = std::fopen(path.c_str(), "rb");
        if (!file_) throw std::runtime_error("test80: cannot open " + path);
        for (Buffer& b : buf_) b.data.resize(opt_.chunk_records);
        reader_ = std::thread([this] { read_loop(); });
    }

    ~Stream() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        reader_.join();
        std::fclose(file_);
    }

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    // Copies the next n records into dst. A batch may span two chunks or two epochs.
    void next_batch(BulletEntry* dst, size_t n) {
        while (n) {
            if (pos_ == have_) take_next_chunk();
            const size_t k = std::min(n, have_ - pos_);
            std::copy(buf_[cur_].data.begin() + pos_, buf_[cur_].data.begin() + pos_ + k, dst);
            pos_ += k;
            dst += k;
            n -= k;
            delivered_ += k;
        }
    }

    // The epoch of the last record delivered; the first epoch is 0.
    uint64_t epoch() const { return epoch_; }

    // Records delivered so far, across all epochs.
    uint64_t records_delivered() const { return delivered_; }

    // Records in one epoch.
    uint64_t records_per_epoch() const { return end_ - opt_.first; }

private:
    struct Buffer {
        std::vector<BulletEntry> data;
        size_t size = 0;
        uint64_t epoch = 0;
        bool ready = false;
    };

    void take_next_chunk() {
        std::unique_lock<std::mutex> lock(mu_);
        if (started_) {
            buf_[cur_].ready = false;
            cur_ ^= 1;
            cv_.notify_all();
        }
        started_ = true;
        cv_.wait(lock, [this] { return buf_[cur_].ready || error_; });
        if (error_) std::rethrow_exception(error_);
        have_ = buf_[cur_].size;
        pos_ = 0;
        epoch_ = buf_[cur_].epoch;
    }

    void read_loop() {
        uint64_t next = opt_.first, epoch = 0, chunk = 0;
        int b = 0;
        try {
            for (;;) {
                {
                    std::unique_lock<std::mutex> lock(mu_);
                    cv_.wait(lock, [&] { return stop_ || !buf_[b].ready; });
                    if (stop_) return;
                }
                Buffer& out = buf_[b];
                const size_t n = static_cast<size_t>(std::min<uint64_t>(opt_.chunk_records, end_ - next));
                if (std::fseek(file_, static_cast<long>(next * sizeof(BulletEntry)), SEEK_SET) != 0 ||
                    std::fread(out.data.data(), sizeof(BulletEntry), n, file_) != n)
                    throw std::runtime_error("test80: read failed");
                if (opt_.shuffle_chunks) {
                    std::mt19937_64 rng(opt_.seed ^ (epoch * 0x9E3779B97F4A7C15ull) ^ (chunk * 0xD1B54A32D192ED03ull));
                    std::shuffle(out.data.begin(), out.data.begin() + n, rng);
                }
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    out.size = n;
                    out.epoch = epoch;
                    out.ready = true;
                }
                cv_.notify_all();
                next += n;
                ++chunk;
                if (next == end_) { next = opt_.first; ++epoch; chunk = 0; }
                b ^= 1;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mu_);
            error_ = std::current_exception();
            cv_.notify_all();
        }
    }

    Options opt_;
    uint64_t end_ = 0;
    std::FILE* file_ = nullptr;
    Buffer buf_[2];
    std::thread reader_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::exception_ptr error_;
    // Consumer state; touched only by the next_batch() thread, except under mu_ in take_next_chunk().
    int cur_ = 0;
    bool started_ = false;
    size_t have_ = 0, pos_ = 0;
    uint64_t epoch_ = 0, delivered_ = 0;
};

} // namespace test80
