"""
Fast, parallel rendering for the GitHub Actions edition.

core.py renders one turn after another on one core. A 45 minute episode is
about 2,700 seconds of audio, which at a real-time factor of ~0.7 is over half
an hour on one core. This module spreads the same work across many runners
and every core on each runner, then joins the pieces.

Commands:

    fast.py plan    <script.txt> <workers>                # print the plan (debug)
    fast.py work    <script.txt> <worker> <workers> <dir> # claim and render pieces into <dir>
    fast.py collect <dir>                                 # fetch every piece from this run's artifacts
    fast.py stitch  <dir> <episode.mp3>                   # join the pieces in order

How the split works
-------------------
1. The script is parsed into turns (parse_script.py) and voices are assigned
   exactly as core.py does, so every runner agrees on who sounds like whom.
2. Each turn is cut into "units" of whole sentences, at most UNIT_CHARS long.
3. Each unit carries the silence that goes before it: GAP_SECONDS between
   turns (as core.py), SENTENCE_GAP between units of the same turn.
4. The units are cut into contiguous "chunks": large ones first, then smaller
   ones, then single units at the end (chunk_plan).
5. Runners do not get a fixed share. Each one claims the next unclaimed chunk,
   renders it, and claims another, until none are left. Runners differ by up
   to three times in speed and some start a minute late, so a fixed share
   leaves the whole episode waiting for the slowest machine; a queue lets fast
   machines do more and late ones pick up what is left. The small chunks at
   the end keep the last runner to finish from being far behind the others.
6. A claim is an issue label, cc-<run>-<NNN>, created through the GitHub API.
   Creating a label that exists fails, so exactly one runner wins each chunk.
   Claims are made on a background thread before a core runs dry, so no core
   waits on GitHub. The labels hold no content; the workflow's tidy job
   deletes them afterwards.
7. Each chunk is encoded to its own mp3. Because every unit brings its own
   leading silence, the episode is the chunk files joined byte for byte in
   chunk order.

core.py is deliberately left untouched (it is shared verbatim with the Claude
skill); this file only imports from it. collect and stitch need nothing but
the standard library.
"""

import json
import os
import queue
import random
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

UNIT_CHARS = 400        # longest unit of text sent to the engine in one call
SENTENCE_GAP = 0.25     # silence between units of the same turn
SAMPLE_RATE = 24000     # Kokoro native, same as core.SAMPLE_RATE
TURN_GAP = 0.4          # silence between turns, same as core.GAP_SECONDS
MP3_KBPS = 64           # mono speech at 24 kHz: ~29 MB for 60 minutes

# Chunk sizes, as a share of the whole script per worker: one round of big
# chunks, one of medium chunks, then the rest one unit at a time.
CHUNK_ROUNDS = (1 / 2, 1 / 4)

_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+")


# --------------------------------------------------------------------------
# Planning (pure: no audio)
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


def chunk_plan(units, workers, rounds=CHUNK_ROUNDS):
    """Cut units into contiguous chunks, largest first, as (start, end) pairs.

    For each fraction f in `rounds`, `workers` chunks of about f/workers of
    the whole text; whatever is left becomes one chunk per unit. Every chunk
    holds at least one unit, chunks cover every unit exactly once, in order.
    Deterministic, so every runner computes the same plan independently.
    """
    if not units:
        return []
    workers = max(1, workers)
    total = sum(len(u["text"]) for u in units)
    budgets = [f * total / workers for f in rounds for _ in range(workers)]
    chunks, i = [], 0
    for budget in budgets:
        if i >= len(units):
            break
        start, size = i, 0
        while i < len(units) and (i == start or size + len(units[i]["text"]) / 2 <= budget):
            size += len(units[i]["text"])
            i += 1
        chunks.append((start, i))
    chunks.extend((j, j + 1) for j in range(i, len(units)))
    return chunks


def plan(script_text, workers):
    from parse_script import parse
    from core import assign_voices
    turns = parse(script_text)
    if not turns:
        raise SystemExit("No turns parsed. Check the script format (SPEAKER: text).")
    turns, mapping = assign_voices(turns)
    units = make_units(turns)
    return turns, mapping, units, chunk_plan(units, workers)


# --------------------------------------------------------------------------
# Claims: who renders which chunk
# --------------------------------------------------------------------------

class LocalClaims:
    """Claims as files in a folder (one machine, or tests). O_EXCL is atomic."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def claimed(self):
        return {int(f[1:]) for f in os.listdir(self.folder) if f.startswith("c")}

    def claim(self, k):
        try:
            os.close(os.open(os.path.join(self.folder, f"c{k:03d}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            return False


class GitHubClaims:
    """Claims as issue labels created through the GitHub API, shared by every runner.

    A label name is unique in a repository, so creating cc-<run>-<NNN> succeeds
    for exactly one runner. Labels were chosen over git refs after timing
    both: a ref takes over a second to create and GitHub writes them one at a
    time per repository, so fifteen runners queued behind each other; a label
    takes a fraction of that. The tidy job deletes them after the run.

    If the API keeps failing, a claim is taken as won: the chunk may then be
    rendered twice, which costs time but never breaks the episode, because
    the stitch keeps one copy of each chunk.
    """

    def __init__(self, repo, token, key, api="https://api.github.com"):
        self.repo, self.token, self.prefix, self.api = repo, token, f"cc-{key}-", api
        self.calls = 0

    def _call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{self.api}/repos/{self.repo}/{path}", data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Accept", "application/vnd.github+json")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        self.calls += 1
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.load(r)

    def claimed(self):
        for attempt in range(3):
            try:
                found, page = set(), 1
                while True:
                    _, labels = self._call("GET", f"labels?per_page=100&page={page}")
                    found |= {int(l["name"][len(self.prefix):]) for l in labels
                              if l["name"].startswith(self.prefix)}
                    if len(labels) < 100:
                        return found
                    page += 1
            except Exception as e:
                print(f"  (could not list claims: {e})", flush=True)
                time.sleep(1 + attempt)
        return set()

    def claim(self, k):
        """True if this runner won chunk k, False if another runner holds it.

        Only a 422 saying the name exists means another runner has it; any
        other refusal is retried after a short random wait.
        """
        for attempt in range(6):
            try:
                self._call("POST", "labels", {"name": f"{self.prefix}{k:03d}", "color": "ededed"})
                return True
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")
                if e.code == 422 and ("already_exists" in body or "already exists" in body):
                    return False
                print(f"  (claim {k}: HTTP {e.code} {body[:120]}, retrying)", flush=True)
            except Exception as e:
                print(f"  (claim {k} failed: {e}, retrying)", flush=True)
            time.sleep(random.uniform(0.2, 0.6) * (attempt + 1))
        return True


def claims_from_env(out_dir):
    repo, run = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_RUN_ID")
    token = os.environ.get("GITHUB_TOKEN")
    if repo and run and token:
        key = f"{run}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
        return GitHubClaims(repo, token, key)
    return LocalClaims(os.path.join(out_dir, ".claims"))


def claim_order(chunks, units):
    """The order chunks are handed out: longest text first.

    The big chunks go first anyway; among the single units at the end, the
    long ones go before the short ones, so the last unit any runner starts is
    a short one and nobody finishes far behind the rest.
    """
    size = [sum(len(u["text"]) for u in units[a:b]) for a, b in chunks]
    return sorted(range(len(chunks)), key=lambda k: -size[k])


def next_chunk(claims, order, first=None, spread=1):
    """Claim a chunk: `first` if it is free, else the next unclaimed one in `order`.

    `order` is a list of chunk numbers, or a count meaning 0, 1, 2... With
    spread > 1 the runner tries a random one of the next `spread` free chunks
    first, so runners asking at the same moment rarely ask for the same chunk.
    Returns the chunk number, or None when every chunk is taken.
    """
    order = list(range(order)) if isinstance(order, int) else list(order)
    if first is not None and first in order and claims.claim(first):
        return first
    lost = set()
    while True:
        taken = claims.claimed() | lost
        free = [k for k in order if k not in taken]
        if not free:
            return None
        if spread > 1:
            pick = random.randrange(min(spread, len(free)))
            free.insert(0, free.pop(pick))
        for k in free:
            if claims.claim(k):
                return k
            lost.add(k)


def work_loop(chunks, claims, submit, events, slots, first=None, on_chunk=None,
              order=None, spread=1):
    """Keep every core busy, claiming the next chunk before a core runs dry.

    submit(unit_index) starts a unit; each finished unit puts
    (unit_index, samples, seconds) on `events` (an exception instead, if it
    failed). Claims run on a background thread and put ("claim", k) on the
    same queue, so no core waits on GitHub: a new claim starts as soon as no
    unit is queued beyond the ones running. When every unit of a chunk is
    back, on_chunk(k, {unit_index: samples}, seconds) is called.
    Returns the chunk numbers this worker rendered, in claim order.
    """
    import threading
    owner, waiting, got, spent = {}, {}, {}, {}
    mine, in_flight, exhausted, claiming = [], 0, False, False
    pick_from = len(chunks) if order is None else order

    def claim_in_background(first_choice):
        try:
            events.put(("claim", next_chunk(claims, pick_from, first_choice, spread)))
        except BaseException as e:  # surface it in the main loop
            events.put(e)

    while True:
        if not exhausted and not claiming and in_flight <= slots:
            claiming = True
            threading.Thread(target=claim_in_background, daemon=True,
                             args=(first if not mine else None,)).start()
        if in_flight == 0 and not claiming:
            return mine
        item = events.get()
        if isinstance(item, BaseException):
            raise item
        if item[0] == "claim":
            claiming, k = False, item[1]
            if k is None:
                exhausted = True
                continue
            mine.append(k)
            a, b = chunks[k]
            waiting[k], got[k], spent[k] = b - a, {}, 0.0
            for i in range(a, b):
                owner[i] = k
                submit(i)
            in_flight += b - a
            continue
        i, samples, secs = item
        in_flight -= 1
        k = owner[i]
        got[k][i] = samples
        spent[k] += secs
        waiting[k] -= 1
        if waiting[k] == 0 and on_chunk:
            on_chunk(k, got.pop(k), spent.pop(k))


# --------------------------------------------------------------------------
# Rendering, on every core of this machine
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


def encode_mp3(audio):
    """float32 mono at SAMPLE_RATE -> mp3 bytes.

    lameenc writes bare constant-bitrate frames with no header, so chunk files
    join cleanly; any encoder padding lands inside the silence that starts
    every unit.
    """
    import lameenc
    import numpy as np
    enc = lameenc.Encoder()
    enc.set_bit_rate(MP3_KBPS)
    enc.set_in_sample_rate(SAMPLE_RATE)
    enc.set_channels(1)
    enc.set_quality(5)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    return enc.encode(pcm) + enc.flush()


def work(script_path, worker, workers, out_dir, cores=None, threads=1, claims=None):
    import multiprocessing as mp
    import numpy as np
    from core import ensure_weights

    started = time.time()
    with open(script_path) as f:
        turns, mapping, units, chunks = plan(f.read(), workers)
    os.makedirs(out_dir, exist_ok=True)
    claims = claims or claims_from_env(out_dir)
    cores = cores or os.cpu_count() or 1
    print(f"Worker {worker}/{workers}: {len(chunks)} chunks in the queue, "
          f"{cores} cores x {threads} thread(s)", flush=True)

    ensure_weights()  # download once, before the processes start
    ctx = mp.get_context("spawn")  # onnxruntime is not fork-safe
    pool = ctx.Pool(cores, initializer=_init_worker, initargs=(threads,))
    done = queue.Queue()

    def submit(i):
        pool.apply_async(_render_unit, (units[i],), callback=done.put,
                         error_callback=lambda e: done.put(e))

    def on_chunk(k, samples, secs):
        a, b = chunks[k]
        clips = []
        for u in units[a:b]:
            if u["gap_before"]:
                clips.append(np.zeros(int(SAMPLE_RATE * u["gap_before"]), dtype=np.float32))
            clips.append(samples[u["index"]].astype(np.float32))
        audio = np.concatenate(clips)
        with open(os.path.join(out_dir, f"chunk-{k:03d}.mp3"), "wb") as f:
            f.write(encode_mp3(audio))
        with open(os.path.join(out_dir, f"chunk-{k:03d}.json"), "w") as f:
            json.dump({"chunk": k, "of": len(chunks), "units": b - a, "worker": worker,
                       "audio_seconds": round(len(audio) / SAMPLE_RATE, 2),
                       "compute_seconds": round(secs, 1), "voice_mapping": mapping}, f)
        print(f"  chunk {k} done: units {a}-{b - 1}, {len(audio) / SAMPLE_RATE:.0f}s of audio, "
              f"{time.time() - started:.0f}s in", flush=True)

    try:
        mine = work_loop(chunks, claims, submit, done, slots=cores,
                         first=worker, on_chunk=on_chunk,
                         order=claim_order(chunks, units), spread=3)
    finally:
        pool.terminate()
    calls = f", {claims.calls} API calls" if hasattr(claims, "calls") else ""
    print(f"Worker {worker}: rendered chunks {mine} in {time.time() - started:.0f}s{calls}", flush=True)


# --------------------------------------------------------------------------
# Collecting and stitching (standard library only)
# --------------------------------------------------------------------------

def missing_chunks(folder):
    """Chunk numbers not yet in `folder`, or None if no chunk has arrived."""
    total, have = None, set()
    for f in os.listdir(folder):
        if f.startswith("chunk-") and f.endswith(".json"):
            with open(os.path.join(folder, f)) as fh:
                total = json.load(fh)["of"]
            if os.path.exists(os.path.join(folder, f[:-5] + ".mp3")):
                have.add(int(f[6:-5]))
    if total is None:
        return None
    return sorted(set(range(total)) - have)


def _gh(path, token, raw=False):
    req = urllib.request.Request(path if path.startswith("http") else f"https://api.github.com/{path}")
    # Unredirected, so the token is not sent on to the storage host when an
    # artifact download redirects there.
    req.add_unredirected_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read() if raw else json.load(r)


def collect(folder, poll=1.0, deadline=1200):
    """Download this run's part-* artifacts as they appear, until no chunk is missing.

    Runs on runner 0 once the queue is empty, so the episode is joined as
    soon as its last chunk lands, without waiting for the other runners to
    shut down.
    Fails, naming the missing chunks, if every render job has ended without them.
    """
    import io
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    repo, run, token = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_TOKEN"]
    os.makedirs(folder, exist_ok=True)
    seen, t0, checks = set(), time.time(), 0
    while True:
        try:
            arts = _gh(f"repos/{repo}/actions/runs/{run}/artifacts?per_page=100", token)["artifacts"]
        except Exception as e:
            print(f"  (could not list artifacts: {e})", flush=True)
            arts = []
        new = [a for a in arts
               if a["name"].startswith("part-") and a["id"] not in seen and not a.get("expired")]

        def fetch(a):
            try:
                return a, _gh(a["archive_download_url"], token, raw=True)
            except Exception as e:
                print(f"  (could not fetch {a['name']}: {e})", flush=True)
                return a, None

        with ThreadPoolExecutor(8) as pool:  # downloads in parallel
            for a, data in pool.map(fetch, new):
                if data is None:
                    continue
                zipfile.ZipFile(io.BytesIO(data)).extractall(folder)
                seen.add(a["id"])
                print(f"  got {a['name']} at {time.time() - t0:.0f}s", flush=True)
        missing = missing_chunks(folder)
        if missing == []:
            return
        checks += 1
        if checks % 5 == 0:
            try:
                jobs = _gh(f"repos/{repo}/actions/runs/{run}/jobs?per_page=100", token)["jobs"]
                me = os.environ.get("RUNNER_NAME")
                render = [j for j in jobs if j["name"].startswith("render") and j.get("runner_name") != me]
                ended = render and all(j["status"] == "completed" for j in render)
                if ended:
                    # One last look, in case the final upload landed after the list above.
                    arts = _gh(f"repos/{repo}/actions/runs/{run}/artifacts?per_page=100", token)["artifacts"]
                    ended = all(a["id"] in seen for a in arts if a["name"].startswith("part-"))
            except Exception as e:
                print(f"  (could not check the render jobs: {e})", flush=True)
                ended = False
            if ended:
                raise SystemExit(f"Every render job has finished but chunks are missing: {missing}")
        if time.time() - t0 > deadline:
            raise SystemExit(f"Gave up waiting for chunks: {missing}")
        time.sleep(poll)


def _fmt(seconds):
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def stitch(folder, out_path, run_started=None):
    missing = missing_chunks(folder)
    if missing is None:
        raise SystemExit(f"No chunk audio found in {folder}")
    if missing:
        raise SystemExit(f"Chunks missing from {folder}: {missing}")
    stats = []
    for f in sorted(os.listdir(folder)):
        if f.startswith("chunk-") and f.endswith(".json"):
            with open(os.path.join(folder, f)) as fh:
                stats.append(json.load(fh))
    stats.sort(key=lambda s: s["chunk"])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as out:
        for s in stats:  # chunk order is episode order
            with open(os.path.join(folder, f"chunk-{s['chunk']:03d}.mp3"), "rb") as f:
                out.write(f.read())

    audio_s = sum(s["audio_seconds"] for s in stats)
    summary = {
        "out_path": out_path,
        "duration": _fmt(audio_s),
        "duration_seconds": round(audio_s, 1),
        "chunks": len(stats),
        "machines_used": len({s["worker"] for s in stats}),
        "compute_seconds": round(sum(s["compute_seconds"] for s in stats), 1),
        "voice_mapping": stats[0]["voice_mapping"],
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
        f"| Machines used | {summary['machines_used']} |",
        f"| Voices | {voices} |",
        "",
    ]
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


def _run_started_from_github():
    """When the workflow run began, from the Actions API."""
    from datetime import datetime
    repo, run_id = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_RUN_ID")
    token = os.environ.get("GITHUB_TOKEN")
    if not (repo and run_id and token):
        return None
    try:
        started = _gh(f"repos/{repo}/actions/runs/{run_id}", token).get("run_started_at")
        return datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp()
    except Exception as e:  # the summary is a nicety, never a failure
        print(f"(could not read run start time: {e})")
        return None


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "plan":
        with open(sys.argv[2]) as f:
            _, mapping, units, chunks = plan(f.read(), int(sys.argv[3]))
        for k, (a, b) in enumerate(chunks):
            chars = sum(len(u["text"]) for u in units[a:b])
            print(f"chunk {k}: units {a}-{b - 1} ({b - a} units, {chars} chars)")
        print(f"{len(units)} units in {len(chunks)} chunks, voices: {mapping}")
    elif cmd == "work":
        work(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5],
             cores=int(os.environ["CLODCASTER_WORKERS"]) if os.environ.get("CLODCASTER_WORKERS") else None,
             threads=int(os.environ.get("CLODCASTER_THREADS", "1")))
    elif cmd == "collect":
        collect(sys.argv[2])
    elif cmd == "stitch":
        started = _run_started_from_github()
        if started is None and len(sys.argv) > 4:
            started = float(sys.argv[4])
        write_github_summary(stitch(sys.argv[2], sys.argv[3], started))
    else:
        print(__doc__)
        sys.exit(2)
