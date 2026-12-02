#!/usr/bin/env python3
"""UCI stop/isready/go/ucinewgame concurrency & reliability torture test."""
import queue
import subprocess
import sys
import threading
import time


def run_stress(engine_path: str, iterations: int = 120):
    proc = subprocess.Popen(
        [engine_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    q: "queue.Queue[str | None]" = queue.Queue()

    def reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            q.put(line.rstrip("\r\n"))
        q.put(None)

    rt = threading.Thread(target=reader, daemon=True)
    rt.start()

    def send(cmd: str):
        assert proc.stdin is not None
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()

    def expect(prefix: str, timeout: float = 5.0):
        deadline = time.monotonic() + timeout
        lines = []
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Timed out waiting for {prefix!r}; last lines: {lines[-5:]}")
            try:
                line = q.get(timeout=rem)
            except queue.Empty:
                raise TimeoutError(f"Timed out waiting for {prefix!r}; last lines: {lines[-5:]}")
            if line is None:
                raise RuntimeError(f"EOF waiting for {prefix!r}; last lines: {lines[-5:]}")
            lines.append(line)
            if line.startswith(prefix):
                return line, lines

    try:
        send("uci")
        expect("uciok")
        send("isready")
        expect("readyok")

        # Test 1: Rapid go infinite -> immediate stop (0ms delay) to stress stopFlag reset race
        for i in range(iterations):
            send("position startpos")
            send("go infinite")
            if i % 3 == 1:
                send("isready")
            send("stop")
            bm, lines = expect("bestmove ", timeout=3.0)
            if i % 3 == 1 and not any(l == "readyok" for l in lines):
                expect("readyok", timeout=3.0)
            assert len(bm.split()) >= 2 and bm.split()[1] != "0000", f"Bad bestmove: {bm}"

        # Test 2: Rapid go movetime 1 / negative wtime / ucinewgame / isready interleaved
        fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "8/8/8/8/8/5k2/4p3/4K3 w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        ]
        for i in range(60):
            if i % 10 == 0:
                send("ucinewgame")
            send(f"position fen {fens[i % len(fens)]}")
            if i % 4 == 0:
                send("go wtime -10 btime -10 winc 0 binc 0")
            elif i % 4 == 1:
                send("go wtime 5 btime 5 winc 0 binc 0")
            elif i % 4 == 2:
                send("go movetime 2")
            else:
                send("go infinite")
                time.sleep(0.002)
                send("isready")
                send("stop")
            bm, lines = expect("bestmove ", timeout=3.0)
            if i % 4 == 3 and not any(l == "readyok" for l in lines):
                expect("readyok", timeout=3.0)
            for l in lines:
                if "readyok" in l and l != "readyok":
                    raise RuntimeError(f"Interleaved readyok line: {l!r}")
                if "bestmove" in l and not l.startswith("bestmove "):
                    raise RuntimeError(f"Interleaved bestmove line: {l!r}")

        # Test 3: Forced mate in 1 with go infinite (must NOT return bestmove before stop)
        send("position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        send("go infinite")
        time.sleep(0.05)
        send("isready")
        _, lines = expect("readyok", timeout=2.0)
        assert not any(l.startswith("bestmove ") for l in lines), f"Premature bestmove in go infinite: {lines}"
        send("stop")
        bm, _ = expect("bestmove ", timeout=3.0)
        assert bm.startswith("bestmove "), f"Unexpected {bm}"

        # Test 4: Checkmate position (0 legal moves)
        send("position fen rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        send("go movetime 50")
        bm, _ = expect("bestmove ", timeout=3.0)
        assert bm == "bestmove 0000", f"Expected bestmove 0000 on mate, got {bm}"

        send("quit")
        proc.wait(timeout=3.0)
        rt.join(timeout=1.0)
        assert proc.returncode == 0, f"Non-zero exit code: {proc.returncode}"
        print(f"PASS: UCI stress test ({iterations} immediate go/stop + 60 low-time/interleaved + infinite/mate checks) on {engine_path}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <engine_binary> [iterations]", file=sys.stderr)
        sys.exit(1)
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    run_stress(sys.argv[1], iters)
