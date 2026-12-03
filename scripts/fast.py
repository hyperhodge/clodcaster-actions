"""
Fast, parallel rendering for the GitHub Actions edition.

core.py renders one turn after another on one core. A 45 minute episode is
about 2,700 seconds of audio, which at a real-time factor of ~0.7 is over half
an hour on one core. This module spreads the same work across many runners
and every core on each runner, then joins the pieces, so the wall-clock time
is roughly the single-core time divided by (runners x cores) plus a fixed
start-up cost.

Three commands:

    fast.py plan   <script.txt> <shards>               # print the plan (debug)
    fast.py render <script.txt> <shard> <shards> <dir> # render one shard to <dir>
    fast.py stitch <dir> <episode.mp3>                 # join every shard, encode mp3

How the split works
-------------------
1. The script is parsed into turns (parse_script.py) and voices are assigned
   exactly as core.py does, so every shard agrees on who sounds like whom.
2. Each turn is cut into "units" of whole sentences, at most UNIT_CHARS long.
   Long monologue turns would otherwise leave one core working while the
   rest sit idle.
3. Each unit carries the silence that goes before it: GAP_SECONDS between
   turns (as core.py), SENTENCE_GAP between units of the same turn.
4. Units are cut into <shards> contiguous runs of roughly equal text length.
   Shard k renders its run to shard-k.wav. Because each unit brings its own
   leading silence, stitching is plain concatenation in shard order.

core.py is deliberately left untouched (it is shared verbatim with the Claude
skill); this file only imports from it. The stitch step needs nothing but the
standard library and ffmpeg, so the stitch job skips installing Python packages.
"""

import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

UNIT_CHARS = 400        # longest unit of text sent to the engine in one call
SENTENCE_GAP = 0.25     # silence between units of the same turn
SAMPLE_RATE = 24000     # Kokoro native, same as core.SAMPLE_RATE
TURN_GAP = 0.4          # silence between turns, same as core.GAP_SECONDS
MP3_KBPS = 64           # mono speech at 24 kHz: ~29 MB for 60 minutes

_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+")


# --------------------------------------------------------------------------
# Planning (pure: no audio, no numpy needed beyond what core imports)
# --------------------------------------------------------------------------

def split_text(text, limit=UNIT_CHARS):
    """Cut one turn into pieces of whole sentences, each at most `limit` chars.

    A single sentence longer than `limit` is cut at the last comma or space
    before the limit, so nothing is ever dropped.
    """
    text = " ".join(text.split())
    if not text:
        return []
    sentences = [s for s in _SENTENCE_END.split(text) if s.strip()]
    pieces, current = [], ""
    for s in sentences:
        while len(s) > limit:
            cut = max(s.rfind(", ", 0, limit), s.rfind(" ", 0, limit))
            if cut <= 0:
                cut = limit
            head, s = s[:cut + 1].strip(), s[cut + 1:].strip()
            if current:
                pieces.append(current)
                current = ""
            pieces.append(head)
        if not s:
            continue
        if current and len(current) + 1 + len(s) > limit:
            pieces.append(current)
            current = s
        else:
            current = f"{current} {s}".strip()
    if current:
        pieces.append(current)
    return pieces


def make_units(turns):
    """Turns (with voice_id) -> ordered units, each with its leading silence."""
    units = []
    for ti, t in enumerate(turns):
        for pi, piece in enumerate(split_text(t["text"])):
            if not units:
                gap = 0.0
            elif pi == 0:
                gap = TURN_GAP
            else:
                gap = SENTENCE_GAP
            units.append({
                "index": len(units),
                "turn": ti,
                "speaker": t["speaker"],
                "voice_id": t["voice_id"],
                "text": piece,
                "gap_before": gap,
            })
    return units


def shard_ranges(units, shards):
    """Cut units into `shards` contiguous runs of roughly equal text length.

    Returns a list of (start, end) index pairs, one per shard; a shard with no
    work gets an empty range. Deterministic, so every runner computes the
    same split independently and no planning job is needed.
    """
    total = sum(len(u["text"]) for u in units) or 1
    # Each unit goes to the shard its midpoint falls in: contiguous, in order,
    # and each shard gets close to total/shards characters.
    owner, acc = [], 0
    for u in units:
        mid = acc + len(u["text"]) / 2
        owner.append(min(shards - 1, int(mid * shards / total)))
        acc += len(u["text"])
    ranges = []
    for k in range(shards):
        idx = [i for i, o in enumerate(owner) if o == k]
        if idx:
            ranges.append((idx[0], idx[-1] + 1))
        else:
            # Empty shard: an empty range placed where it would sit in order.
            pos = next((i for i, o in enumerate(owner) if o > k), len(units))
            ranges.append((pos, pos))
    return ranges


def plan(script_text, shards):
    from parse_script import parse
    from core import assign_voices
    turns = parse(script_text)
    if not turns:
        raise SystemExit("No turns parsed. Check the script format (SPEAKER: text).")
    turns, mapping = assign_voices(turns)
    units = make_units(turns)
    return turns, mapping, units, shard_ranges(units, shards)


# --------------------------------------------------------------------------
# Rendering one shard, on every core of this machine
# --------------------------------------------------------------------------

_engine = None


def _init_worker(threads):
    """One engine per worker process, each pinned to `threads` ONNX threads.

    Several single-threaded processes beat one many-threaded process for a
    model this small: per-call work is short, so thread hand-offs dominate.
    """
    global _engine
    import onnxruntime as ort
    from kokoro_onnx import Kokoro
    from core import ensure_weights
    model_path, voices_path = ensure_weights()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(model_path, sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    _engine = Kokoro.from_session(session, voices_path)


def _render_unit(unit):
    t0 = time.time()
    samples, sr = _engine.create(unit["text"], voice=unit["voice_id"],
                                 speed=1.0, lang="en-gb")
    return unit["index"], samples, time.time() - t0


def render(script_path, shard, shards, out_dir, workers=None, threads=1):
    import multiprocessing as mp
    import numpy as np
    import soundfile as sf
    from core import ensure_weights

    started = time.time()
    with open(script_path) as f:
        turns, mapping, units, ranges = plan(f.read(), shards)
    start, end = ranges[shard]
    mine = units[start:end]
    os.makedirs(out_dir, exist_ok=True)
    stats_path = os.path.join(out_dir, f"shard-{shard:03d}.json")
    mp3_path = os.path.join(out_dir, f"shard-{shard:03d}.mp3")

    if not mine:
        with open(stats_path, "w") as f:
            json.dump({"shard": shard, "units": 0, "audio_seconds": 0}, f)
        print(f"Shard {shard}: nothing to do (script is short).")
        return

    ensure_weights()  # download once, before the workers start
    workers = workers or os.cpu_count() or 1
    workers = min(workers, len(mine))
    print(f"Shard {shard}/{shards}: {len(mine)} units, {sum(len(u['text']) for u in mine)} chars, "
          f"{workers} workers x {threads} thread(s)", flush=True)

    # Longest first, so the last unit to finish is a short one.
    order = sorted(mine, key=lambda u: -len(u["text"]))
    results, compute = {}, 0.0
    ctx = mp.get_context("spawn")  # onnxruntime is not fork-safe
    with ctx.Pool(workers, initializer=_init_worker, initargs=(threads,)) as pool:
        for idx, samples, secs in pool.imap_unordered(_render_unit, order, chunksize=1):
            results[idx] = samples
            compute += secs
            print(f"  unit {idx} done ({len(results)}/{len(mine)})", flush=True)

    clips = []
    for u in mine:
        if u["gap_before"]:
            clips.append(np.zeros(int(SAMPLE_RATE * u["gap_before"]), dtype=np.float32))
        clips.append(results[u["index"]].astype(np.float32))
    audio = np.concatenate(clips)
    # Each shard encodes its own mp3 (in parallel with the other shards), so
    # the stitch step only joins bytes and needs no ffmpeg. lameenc writes bare
    # constant-bitrate frames with no header, so the files join cleanly; any
    # encoder padding lands inside the silence that starts every unit.
    import lameenc
    enc = lameenc.Encoder()
    enc.set_bit_rate(MP3_KBPS)
    enc.set_in_sample_rate(SAMPLE_RATE)
    enc.set_channels(1)
    enc.set_quality(5)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    with open(mp3_path, "wb") as f:
        f.write(enc.encode(pcm))
        f.write(enc.flush())

    audio_s = len(audio) / SAMPLE_RATE
    wall = time.time() - started
    stats = {
        "shard": shard,
        "units": len(mine),
        "first_unit": start,
        "last_unit": end - 1,
        "audio_seconds": round(audio_s, 1),
        "wall_seconds": round(wall, 1),
        "compute_seconds": round(compute, 1),
        "workers": workers,
        "voice_mapping": mapping,
    }
    with open(stats_path, "w") as f:
        json.dump(stats, f)
    print(json.dumps(stats), flush=True)


# --------------------------------------------------------------------------
# Stitching (standard library + ffmpeg only)
# --------------------------------------------------------------------------

def _fmt(seconds):
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def stitch(shard_dir, out_path, run_started=None):
    parts = sorted(f for f in os.listdir(shard_dir) if f.startswith("shard-") and f.endswith(".mp3"))
    if not parts:
        raise SystemExit(f"No shard audio found in {shard_dir}")
    stats = []
    for f in sorted(os.listdir(shard_dir)):
        if f.startswith("shard-") and f.endswith(".json"):
            with open(os.path.join(shard_dir, f)) as fh:
                stats.append(json.load(fh))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as out:
        for p in parts:  # shard order is episode order
            with open(os.path.join(shard_dir, p), "rb") as f:
                out.write(f.read())

    audio_s = sum(s.get("audio_seconds", 0) for s in stats)
    busy = [s for s in stats if s.get("units")]
    summary = {
        "out_path": out_path,
        "duration": _fmt(audio_s),
        "duration_seconds": round(audio_s, 1),
        "shards_used": len(busy),
        "slowest_shard_seconds": max((s["wall_seconds"] for s in busy), default=0),
        "compute_seconds": round(sum(s.get("compute_seconds", 0) for s in busy), 1),
        "voice_mapping": busy[0]["voice_mapping"] if busy else {},
    }
    if run_started:
        summary["made_in"] = _fmt(time.time() - run_started)
        summary["made_in_seconds"] = round(time.time() - run_started, 1)
    print(json.dumps(summary, indent=2))
    return summary


def write_github_summary(summary):
    """Add a short, readable table to the Actions run page."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    voices = ", ".join(f"{k} as {v}" for k, v in summary["voice_mapping"].items())
    lines = [
        "## Your episode is ready",
        "",
        "Download **episode** from the Artifacts list at the bottom of this page.",
        "",
        "| | |",
        "|---|---|",
        f"| Episode length | {summary['duration']} |",
    ]
    if "made_in" in summary:
        lines.append(f"| Made in | {summary['made_in']} (from pressing Run to the mp3) |")
    lines += [
        f"| Machines used | {summary['shards_used']} |",
        f"| Voices | {voices} |",
        "",
    ]
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


def _run_started_from_github():
    """When the workflow run began, from the Actions API (no extra permissions)."""
    import urllib.request
    from datetime import datetime
    repo, run_id = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_RUN_ID")
    token = os.environ.get("GITHUB_TOKEN")
    if not (repo and run_id):
        return None
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/actions/runs/{run_id}")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            started = json.load(r).get("run_started_at")
        return datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp()
    except Exception as e:  # the summary is a nicety, never a failure
        print(f"(could not read run start time: {e})")
        return None


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "plan":
        with open(sys.argv[2]) as f:
            _, mapping, units, ranges = plan(f.read(), int(sys.argv[3]))
        for k, (a, b) in enumerate(ranges):
            chars = sum(len(u["text"]) for u in units[a:b])
            print(f"shard {k}: units {a}-{b - 1} ({b - a} units, {chars} chars)")
        print(f"{len(units)} units, voices: {mapping}")
    elif cmd == "render":
        render(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5],
               workers=int(os.environ["CLODCASTER_WORKERS"]) if os.environ.get("CLODCASTER_WORKERS") else None,
               threads=int(os.environ.get("CLODCASTER_THREADS", "1")))
    elif cmd == "stitch":
        started = _run_started_from_github()
        if started is None and len(sys.argv) > 4:
            started = float(sys.argv[4])
        write_github_summary(stitch(sys.argv[2], sys.argv[3], started))
    else:
        print(__doc__)
        sys.exit(2)
