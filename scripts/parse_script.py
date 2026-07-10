"""
Parse a plain-text podcast script into turns for core.synthesise().

The Claude skill uses Claude to normalise any raw format. A GitHub runner has no
LLM, so this target asks the user to write a simple, unambiguous format:

    # Optional YAML-ish header lines (key: value), then blank line, then turns.
    # Voice mapping is optional; defaults are British emma (F) + george (M).

    ALEX: Welcome to the show.
    SAM: Good to be here.
    ALEX: So, valuations. What's going on?

Rules:
  - Each turn is `SPEAKER: text`. A line without a `SPEAKER:` prefix is treated
    as a continuation of the previous turn.
  - Lines starting with `#` are comments and ignored.
  - A leading block of `key: value` lines before the first turn is config:
      voice.ALEX: daniel        # override a speaker's voice
      voice.SAM: bf_lily
  - Speakers with no override map, in first-seen order, to emma then george.
"""

import json
import re
import sys

TURN_RE = re.compile(r"^\s*([A-Za-z0-9 _'-]{1,40}?)\s*:\s*(.*)$")
VOICE_RE = re.compile(r"^\s*voice\.([A-Za-z0-9 _'-]{1,40}?)\s*:\s*(.+)$", re.IGNORECASE)


def parse(text):
    lines = text.splitlines()
    voice_overrides = {}
    turns = []
    in_body = False

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            in_body = True  # blank line ends the optional header
            continue
        if line.lstrip().startswith("#"):
            continue

        # Header config (only before the first turn): voice.SPEAKER: voiceid
        if not in_body and not turns:
            vm = VOICE_RE.match(line)
            if vm:
                voice_overrides[vm.group(1).strip()] = vm.group(2).strip()
                continue

        m = TURN_RE.match(line)
        if m and m.group(2) != "":
            in_body = True
            speaker = m.group(1).strip()
            turns.append({"speaker": speaker, "text": m.group(2).strip()})
        elif turns:
            # continuation of previous turn
            turns[-1]["text"] += " " + line.strip()
        # else: stray preamble line before any turn — ignore

    # apply voice overrides onto the first turn of each speaker
    seen = set()
    for t in turns:
        if t["speaker"] in voice_overrides and t["speaker"] not in seen:
            t["voice"] = voice_overrides[t["speaker"]]
            seen.add(t["speaker"])

    return turns


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "script.txt"
    out = sys.argv[2] if len(sys.argv) > 2 else "turns.json"
    with open(src) as f:
        turns = parse(f.read())
    if not turns:
        print("No turns parsed. Check the script format (SPEAKER: text).", file=sys.stderr)
        sys.exit(1)
    with open(out, "w") as f:
        json.dump(turns, f, indent=2)
    print(f"Parsed {len(turns)} turns from {src} -> {out}")
