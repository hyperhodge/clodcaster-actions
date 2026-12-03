"""Tests for the parallel split, the shared queue and the stitch (no audio, no model needed)."""

import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from fast import (TURN_GAP, SENTENCE_GAP, LocalClaims, chunk_plan, claim_order, make_units,  # noqa: E402
                  missing_chunks, next_chunk, split_text, stitch, work_loop)


def words(s):
    return s.split()


class SplitText(unittest.TestCase):
    def test_short_turn_is_one_piece(self):
        self.assertEqual(split_text("Hello there. How are you?"), ["Hello there. How are you?"])

    def test_nothing_is_dropped(self):
        text = " ".join(f"Sentence number {i} is here, with a clause." for i in range(60))
        pieces = split_text(text, limit=120)
        self.assertEqual(words(" ".join(pieces)), words(text))
        self.assertTrue(all(len(p) <= 120 for p in pieces))

    def test_one_giant_sentence_is_cut(self):
        text = "word " * 300
        pieces = split_text(text, limit=100)
        self.assertEqual(words(" ".join(pieces)), words(text))
        self.assertTrue(all(len(p) <= 100 for p in pieces))

    def test_empty(self):
        self.assertEqual(split_text("   "), [])


class Units(unittest.TestCase):
    def turns(self, n, length=900):
        return [{"speaker": "AB"[i % 2], "voice_id": "bf_emma", "text": ("Some words here. " * (length // 17))}
                for i in range(n)]

    def test_gaps(self):
        units = make_units(self.turns(3))
        self.assertEqual(units[0]["gap_before"], 0.0)
        for prev, u in zip(units, units[1:]):
            expected = TURN_GAP if u["turn"] != prev["turn"] else SENTENCE_GAP
            self.assertEqual(u["gap_before"], expected)

    def test_chunks_cover_everything_in_order(self):
        units = make_units(self.turns(40))
        for workers in (1, 3, 12, 18, 50):
            chunks = chunk_plan(units, workers)
            covered = [i for a, b in chunks for i in range(a, b)]
            self.assertEqual(covered, list(range(len(units))))
            self.assertTrue(all(b > a for a, b in chunks))

    def test_big_chunks_first_single_units_last(self):
        units = make_units(self.turns(60))
        chunks = chunk_plan(units, 6)
        sizes = [sum(len(u["text"]) for u in units[a:b]) for a, b in chunks]
        total = sum(sizes)
        first, second = sizes[:6], sizes[6:12]
        self.assertGreater(min(first), max(second))
        self.assertLess(max(first), 1.3 * total / 12)
        self.assertTrue(all(b - a == 1 for a, b in chunks[12:]))
        self.assertGreater(len(chunks), 12)

    def test_short_script_still_covered(self):
        units = make_units(self.turns(1, length=100))
        chunks = chunk_plan(units, 18)
        self.assertLessEqual(len(chunks), len(units))
        self.assertEqual(sum(b - a for a, b in chunks), len(units))

    def test_no_units_no_chunks(self):
        self.assertEqual(chunk_plan([], 18), [])


class SharedQueue(unittest.TestCase):
    """Several workers sharing one claim folder: every chunk once, fast ones doing more."""

    def test_claims_are_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = LocalClaims(d), LocalClaims(d)
            self.assertTrue(a.claim(3))
            self.assertFalse(b.claim(3))
            self.assertEqual(b.claimed(), {3})

    def test_next_chunk_prefers_own_then_lowest_free(self):
        with tempfile.TemporaryDirectory() as d:
            c = LocalClaims(d)
            self.assertEqual(next_chunk(c, 5, first=2), 2)
            self.assertEqual(next_chunk(c, 5, first=2), 0)
            self.assertEqual(next_chunk(c, 5), 1)
            self.assertEqual(next_chunk(c, 5, first=9), 3)
            self.assertEqual(next_chunk(c, 5), 4)
            self.assertIsNone(next_chunk(c, 5))

    def test_next_chunk_follows_the_order_given(self):
        with tempfile.TemporaryDirectory() as d:
            c = LocalClaims(d)
            got = [next_chunk(c, [4, 1, 3, 0, 2]) for _ in range(6)]
            self.assertEqual(got, [4, 1, 3, 0, 2, None])

    def test_spread_still_claims_everything_once(self):
        with tempfile.TemporaryDirectory() as d:
            c = LocalClaims(d)
            got = [next_chunk(c, 20, spread=3) for _ in range(21)]
            self.assertIsNone(got[-1])
            self.assertEqual(sorted(got[:-1]), list(range(20)))

    def test_stale_list_of_claims_cannot_loop_forever(self):
        class Stale:
            def claimed(self):
                return set()          # a list that never shows anything taken

            def claim(self, k):
                return False          # but every chunk is taken
        self.assertIsNone(next_chunk(Stale(), 10))

    def test_claim_order_is_longest_first(self):
        units = [{"text": "x" * n} for n in (50, 400, 10, 300, 200)]
        chunks = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
        self.assertEqual(claim_order(chunks, units), [1, 3, 4, 0, 2])

    def run_workers(self, delays, n_units=60):
        """Threads standing in for runners; each unit takes `delay` seconds."""
        chunks = [(0, 4), (4, 8), (8, 10), (10, 12)] + [(j, j + 1) for j in range(12, n_units)]
        done, lock = {}, threading.Lock()
        with tempfile.TemporaryDirectory() as d:
            def runner(w, delay):
                q = queue.Queue()

                def submit(i):
                    time.sleep(delay)
                    q.put((i, f"audio{i}", delay))

                def on_chunk(k, samples, secs):
                    a, b = chunks[k]
                    self.assertEqual(sorted(samples), list(range(a, b)))
                    with lock:
                        done.setdefault(k, []).append(w)

                work_loop(chunks, LocalClaims(d), submit, q, slots=2, first=w, on_chunk=on_chunk)

            threads = [threading.Thread(target=runner, args=(w, s)) for w, s in enumerate(delays)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        return chunks, done

    def test_every_chunk_rendered_exactly_once(self):
        chunks, done = self.run_workers([0.001, 0.003, 0.0005, 0.002])
        self.assertEqual(sorted(done), list(range(len(chunks))))
        self.assertTrue(all(len(w) == 1 for w in done.values()))

    def test_slow_claims_do_not_leave_cores_idle(self):
        """Claims run ahead on a thread: 20 one-unit chunks, each claim as slow as a unit."""
        from concurrent.futures import ThreadPoolExecutor

        class SlowClaims(LocalClaims):
            def claim(self, k):
                time.sleep(0.03)
                return super().claim(k)

        chunks = [(i, i + 1) for i in range(20)]
        q = queue.Queue()
        with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(1) as core:
            def submit(i):
                core.submit(lambda: (time.sleep(0.03), q.put((i, None, 0.03))))
            t0 = time.time()
            mine = work_loop(chunks, SlowClaims(d), submit, q, slots=1)
            wall = time.time() - t0
        self.assertEqual(sorted(mine), list(range(20)))
        # Claim then render, one after the other, would take 20 x 0.06 = 1.2s.
        self.assertLess(wall, 0.95)

    def test_fast_workers_take_more(self):
        chunks, done = self.run_workers([0.0005, 0.02])
        per = {0: 0, 1: 0}
        for (w,) in done.values():
            per[w] += 1
        self.assertGreater(per[0], 3 * per[1])


class Stitch(unittest.TestCase):
    def write_chunk(self, d, k, of, data):
        with open(os.path.join(d, f"chunk-{k:03d}.mp3"), "wb") as f:
            f.write(data)
        with open(os.path.join(d, f"chunk-{k:03d}.json"), "w") as f:
            json.dump({"chunk": k, "of": of, "worker": k % 2, "audio_seconds": 1.0,
                       "compute_seconds": 0.5, "voice_mapping": {"A": "x"}}, f)

    def test_waits_for_every_chunk_then_joins_in_order(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(missing_chunks(d))
            for k in (2, 0, 11, 1):
                self.write_chunk(d, k, 12, bytes([k]) * 3)
            self.assertEqual(missing_chunks(d), list(range(3, 11)))
            with self.assertRaises(SystemExit):
                stitch(d, os.path.join(d, "out.mp3"))
            for k in range(3, 11):
                self.write_chunk(d, k, 12, bytes([k]) * 3)
            self.assertEqual(missing_chunks(d), [])
            out = os.path.join(d, "out", "episode.mp3")
            summary = stitch(d, out)
            with open(out, "rb") as f:
                self.assertEqual(f.read(), b"".join(bytes([k]) * 3 for k in range(12)))
            self.assertEqual(summary["chunks"], 12)
            self.assertEqual(summary["machines_used"], 2)


if __name__ == "__main__":
    unittest.main()
