"""
Parser tests for the Actions edition. Run: python evals/test_parser.py
Exercises the SPEAKER: text format, continuations, comments, and voice overrides.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import parse_script  # noqa: E402


def check(name, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    return cond


def main():
    ok = True

    # Basic two-speaker parse
    turns = parse_script.parse("ALEX: Hello.\nSAM: Hi there.")
    ok &= check("two turns parsed", len(turns) == 2)
    ok &= check("speakers correct", turns[0]["speaker"] == "ALEX" and turns[1]["speaker"] == "SAM")

    # Continuation line (no SPEAKER: prefix) merges into previous turn
    turns = parse_script.parse("ALEX: First part.\nsecond part.\nSAM: Reply.")
    ok &= check("continuation merged", turns[0]["text"] == "First part. second part.")
    ok &= check("continuation did not create a turn", len(turns) == 2)

    # Comments ignored
    turns = parse_script.parse("# a comment\nALEX: Hello.\n# another\nSAM: Hi.")
    ok &= check("comments ignored", len(turns) == 2)

    # Voice override in header
    turns = parse_script.parse("voice.SAM: daniel\n\nALEX: Hi.\nSAM: Hello.")
    sam = next(t for t in turns if t["speaker"] == "SAM")
    ok &= check("voice override captured", sam.get("voice") == "daniel")
    ok &= check("override only on first SAM turn",
                sum(1 for t in turns if t.get("voice")) == 1)

    # Override applies to first occurrence only, even with repeats
    turns = parse_script.parse("voice.ALEX: lily\n\nALEX: One.\nSAM: Two.\nALEX: Three.")
    alex_turns = [t for t in turns if t["speaker"] == "ALEX"]
    ok &= check("override on first ALEX only",
                alex_turns[0].get("voice") == "lily" and "voice" not in alex_turns[1])

    # Empty / no-turn input returns nothing
    ok &= check("empty input yields no turns", parse_script.parse("# just a comment\n") == [])

    print()
    print("ALL PASS" if ok else "SOME FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
