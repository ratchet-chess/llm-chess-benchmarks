// Checks resources/datasets/test80_loader.hpp against the test80 validation file.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -pthread -I../resources/datasets test80_loader_test.cpp -o test80_loader_test
// Run:   ./test80_loader_test <test80-val-500k.bullet> <work-dir>
// It writes two small edge-case files into <work-dir> and exits 0 when every check passes.
#include "test80_loader.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <unordered_map>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::cerr << "FAIL line " << __LINE__ << ": " #c "\n"; ++fails; } } while (0)

// FNV-1a of one record; summed over a set, it gives an order-independent fingerprint.
static uint64_t fingerprint(const test80::BulletEntry& e) {
    uint64_t x = 1469598103934665603ull;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(&e);
    for (int i = 0; i < 32; ++i) x = (x ^ p[i]) * 1099511628211ull;
    return x;
}
static bool same(const test80::BulletEntry& a, const test80::BulletEntry& b) { return std::memcmp(&a, &b, 32) == 0; }

static void write_prefix(const std::string& src, const std::string& dst, size_t bytes) {
    std::ifstream in(src, std::ios::binary);
    std::vector<char> buf(bytes);
    in.read(buf.data(), static_cast<std::streamsize>(bytes));
    std::ofstream(dst, std::ios::binary).write(buf.data(), static_cast<std::streamsize>(bytes));
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage: " << argv[0] << " <test80-val-500k.bullet> <work-dir>\n"; return 2; }
    const std::string val = argv[1], bad = std::string(argv[2]) + "/bad.bullet", tiny = std::string(argv[2]) + "/tiny.bullet";
    write_prefix(val, bad, 1000);  // not a multiple of 32 bytes
    write_prefix(val, tiny, 3200); // 100 records, smaller than one chunk

    const auto all = test80::load_all(val);
    const size_t N = all.size();
    CHECK(N == 500000);
    CHECK(test80::count_records(val) == N);
    CHECK(test80::load_all(val, 10).size() == 10);

    // Decoding: one king per side at ksq / opp_ksq, and every input index in range.
    long bad_kings = 0, bad_index = 0, bad_ksq = 0, bad_count = 0;
    for (const auto& e : all) {
        test80::PieceOnSquare p[32];
        const int n = test80::decode(e, p);
        if (n != __builtin_popcountll(e.occ)) ++bad_count;
        int own = 0, opp = 0;
        for (int i = 0; i < n; ++i) {
            const int a = test80::feature768_stm(p[i]), b = test80::feature768_opp(p[i]);
            if (a < 0 || a >= 768 || b < 0 || b >= 768) ++bad_index;
            if (p[i].pt == test80::King && p[i].side == 0) { ++own; if (p[i].sq != e.ksq) ++bad_ksq; }
            if (p[i].pt == test80::King && p[i].side == 1) { ++opp; if ((p[i].sq ^ 56) != e.opp_ksq) ++bad_ksq; }
        }
        if (own != 1 || opp != 1) ++bad_kings;
    }
    CHECK(bad_count == 0); CHECK(bad_kings == 0); CHECK(bad_index == 0); CHECK(bad_ksq == 0);
    CHECK(test80::result01(all[0]) == 0.5f * all[0].result);

    // FEN shape: eight ranks of eight squares, White to move.
    for (size_t i = 0; i < 1000; ++i) {
        const std::string f = test80::to_fen(all[i]);
        int squares = 0, ranks = 1;
        const std::string tail = " w - - 0 1";
        bool ok = f.size() > tail.size() && f.compare(f.size() - tail.size(), tail.size(), tail) == 0;
        for (char c : f.substr(0, f.find(' '))) {
            if (c == '/') { ok &= squares == 8; squares = 0; ++ranks; }
            else squares += (c >= '1' && c <= '8') ? c - '0' : 1;
        }
        CHECK(ok && squares == 8 && ranks == 8);
    }

    // In order: the stream equals the file across chunk boundaries with an odd batch size, then wraps.
    {
        test80::Stream::Options o;
        o.chunk_records = 70001;
        test80::Stream s(val, o);
        std::vector<test80::BulletEntry> b(12345);
        size_t seen = 0;
        long mismatch = 0;
        while (seen + b.size() <= N) {
            s.next_batch(b.data(), b.size());
            for (size_t i = 0; i < b.size(); ++i) mismatch += !same(b[i], all[seen + i]);
            seen += b.size();
        }
        CHECK(mismatch == 0); CHECK(s.epoch() == 0);
        s.next_batch(b.data(), b.size());  // crosses into epoch 1
        const size_t rest = N - seen;
        for (size_t i = 0; i < rest; ++i) mismatch += !same(b[i], all[seen + i]);
        for (size_t i = rest; i < b.size(); ++i) mismatch += !same(b[i], all[i - rest]);
        CHECK(mismatch == 0); CHECK(s.epoch() == 1);
        CHECK(s.records_delivered() == seen + b.size());
        CHECK(s.records_per_epoch() == N);
    }

    // Shuffled: each epoch is a permutation of the file, records stay in their chunk, and a seed repeats its order.
    {
        test80::Stream::Options o;
        o.chunk_records = size_t(1) << 17;
        o.shuffle_chunks = true;
        o.seed = 7;
        test80::Stream s(val, o);
        uint64_t ref = 0;
        for (const auto& e : all) ref += fingerprint(e);
        std::vector<test80::BulletEntry> e0(N), e1(N);
        s.next_batch(e0.data(), N); CHECK(s.epoch() == 0);
        s.next_batch(e1.data(), N); CHECK(s.epoch() == 1);
        uint64_t f0 = 0, f1 = 0;
        long moved = 0, differ = 0;
        for (size_t i = 0; i < N; ++i) {
            f0 += fingerprint(e0[i]); f1 += fingerprint(e1[i]);
            moved += !same(e0[i], all[i]); differ += !same(e0[i], e1[i]);
        }
        CHECK(f0 == ref); CHECK(f1 == ref);
        CHECK(moved > long(N / 2)); CHECK(differ > long(N / 2));
        std::unordered_map<uint64_t, size_t> where;
        for (size_t i = 0; i < N; ++i) where[fingerprint(all[i])] = i;
        long out_of_chunk = 0;
        for (size_t i = 0; i < N; i += 997) {
            const auto it = where.find(fingerprint(e0[i]));
            if (it != where.end() && it->second / o.chunk_records != i / o.chunk_records) ++out_of_chunk;
        }
        CHECK(out_of_chunk < 5);  // only duplicate records can land elsewhere
        test80::Stream again(val, o);
        std::vector<test80::BulletEntry> r(N);
        again.next_batch(r.data(), N);
        long repeat_mismatch = 0;
        for (size_t i = 0; i < N; ++i) repeat_mismatch += !same(r[i], e0[i]);
        CHECK(repeat_mismatch == 0);
    }

    // A range, and a file smaller than one chunk.
    {
        test80::Stream::Options o;
        o.first = 1000; o.count = 5000; o.chunk_records = 3000;
        test80::Stream s(val, o);
        std::vector<test80::BulletEntry> b(7000);
        s.next_batch(b.data(), b.size());
        long mismatch = 0;
        for (size_t i = 0; i < b.size(); ++i) mismatch += !same(b[i], all[1000 + i % 5000]);
        CHECK(mismatch == 0); CHECK(s.epoch() == 1);
        test80::Stream t(tiny);
        std::vector<test80::BulletEntry> c(250);
        t.next_batch(c.data(), c.size());
        CHECK(same(c[249], all[49])); CHECK(t.epoch() == 2);
    }

    // Errors.
    auto throws = [](auto f) { try { f(); } catch (const std::runtime_error&) { return true; } return false; };
    CHECK(throws([&] { test80::count_records(bad); }));
    CHECK(throws([&] { test80::Stream s(bad); }));
    CHECK(throws([&] { test80::load_all(std::string(argv[2]) + "/missing.bullet"); }));
    CHECK(throws([&] { test80::Stream::Options o; o.first = N; test80::Stream s(val, o); }));
    CHECK(throws([&] { test80::Stream::Options o; o.first = 10; o.count = N; test80::Stream s(val, o); }));
    { test80::Stream s(val); }  // destroyed before any read

    std::cout << (fails ? "FAILED: " : "OK: ") << fails << " failed checks\n";
    return fails != 0;
}
