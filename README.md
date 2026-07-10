# ClodCaster — GitHub Actions edition

Turn a plain-text script into a podcast-style audio episode with distinct neural
voices. Runs entirely in GitHub Actions: no API keys, no paid TTS, nothing to
host. Free for public repositories.

Two British hosts by default (female + male), clean turn-taking, output as an
downloadable `.mp3`. Speech is generated with [Kokoro](https://github.com/thewh1teagle/kokoro-onnx)
(fp16 ONNX) on the free Actions runner.

## How to use

1. Fork or use this repo as a template.
2. Edit `script.txt`. Format is one turn per line:

   ```
   ALEX: Welcome to the show.
   SAM: Good to be here.
   ALEX: So, let's get into it.
   ```

   A line with no `SPEAKER:` prefix continues the previous turn. Lines starting
   with `#` are comments. To override a speaker's voice, add a header before the
   first turn:

   ```
   voice.ALEX: emma
   voice.SAM: daniel
   ```

3. Commit. The workflow runs automatically, or trigger it manually from the
   **Actions** tab (**Generate podcast** → **Run workflow**).
4. When it finishes, download `episode.mp3` from the run's **Artifacts**.

## Voices

British female: `emma`, `alice`, `lily`. British male: `george`, `daniel`,
`lewis`. Any Kokoro voice ID also works (e.g. `af_heart`, `am_michael` for US
accents) — use it in a `voice.SPEAKER:` header.

## What this is and isn't

Distinct voices reading their turns cleanly, with natural pauses. It produces
clear turn-by-turn narration, not the overlapping, improvised conversation you get
from some commercial audio-overview tools. For a two-host explainer or an
interview read-through, it does the job well.

## How it works

- `scripts/parse_script.py` turns `script.txt` into a list of tagged turns.
- `scripts/core.py` fetches the Kokoro voice model (~197MB, cached between runs),
  synthesises each turn, and stitches them into an mp3 with `ffmpeg`.
- `.github/workflows/podcast.yml` wires it together and uploads the result.

`core.py` is shared verbatim with the
[Claude skill](https://github.com/hyperhodge/clodcaster) version of this tool,
which normalises *any* raw script format using Claude (no fixed format needed) and
runs inside claude.ai. This Actions edition trades the free-form input for working
anywhere with a GitHub account.

## Cost

Free for public repositories (GitHub Actions minutes are free for public repos).
Private repos consume Actions minutes from your account's allowance.

## Credits

Voices: [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) via
[kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx). Kokoro is Apache-2.0
licensed.

## Licence

Apache 2.0. See [LICENSE](./LICENSE) and [NOTICE](./NOTICE). Built on the
Apache-2.0 licensed Kokoro model; voice weights are fetched at runtime, not
redistributed here.
