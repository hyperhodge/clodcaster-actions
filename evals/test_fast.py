"""Tests for the parallel split (no audio, no model needed)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from fast import TURN_GAP, SENTENCE_GAP, make_units, shard_ranges, split_text  # noqa: E402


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

    def test_shards_cover_everything_in_order(self):
        units = make_units(self.turns(40))
        for shards in (1, 3, 12, 50):
            ranges = shard_ranges(units, shards)
            self.assertEqual(len(ranges), shards)
            covered = [i for a, b in ranges for i in range(a, b)]
            self.assertEqual(covered, list(range(len(units))))

    def test_shards_are_balanced(self):
        units = make_units(self.turns(40))
        ranges = shard_ranges(units, 12)
        sizes = [sum(len(u["text"]) for u in units[a:b]) for a, b in ranges]
        self.assertLess(max(sizes), 1.5 * (sum(sizes) / 12))

    def test_short_script_leaves_shards_empty(self):
        units = make_units(self.turns(1, length=100))
        ranges = shard_ranges(units, 12)
        self.assertEqual(sum(b - a for a, b in ranges), len(units))


if __name__ == "__main__":
    unittest.main()
