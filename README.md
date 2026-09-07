# genai-eval-harness

An eval harness for AI image generation. Pluggable LLM-as-judge graders, a deterministic
pass/fail manifest, and — the part that matters — a plan to measure the judge itself against
human labels.

Most AI-generation QA is a person squinting at a contact sheet. Most automated QA is a single
blended score from a single prompt that nobody has ever checked for accuracy. This is an
attempt at the third thing: independent graders whose agreement with a human reviewer is a
number you can report.

## Status

**Week 1 of 5. Working, unvalidated.** The graders run, the manifest is emitted from code, and
the batch loop is real. The judge-validation layer (`v0.3`) does not exist yet, which means
**no claim in this repo's output has been measured against a human reviewer.** See Roadmap.

## Why the graders are separate

One prompt that scores "quality" gives you one number that hides which dimension is
unreliable. Four graders, each scoring one dimension in its own call, give you four numbers
you can validate independently — so when the judge disagrees with a human, you know *which*
grader to fix.

| Grader | Judges |
|---|---|
| `character` | Faces, colors, outfits, forms, and marks against reference images |
| `anatomy` | Hands, faces, limbs, duplicated or fused parts, melted backgrounds |
| `adherence` | Whether the requested action, framing, and panel count actually rendered |
| `text` | In-image text: signage, wordmarks, jersey numbers |

## Use

```bash
pip install -e .
export ANTHROPIC_API_KEY=...

genai-eval run ./shots --spec spec.json
```

`spec.json` is the machine-readable version of "restate the request before looking at the
output":

```json
{
  "batch": "ep01_shots_2026-08-16",
  "spec": "One-line restatement of what was requested.",
  "rules": "Hard rules. Breaking one is critical regardless of score.",
  "style": "Expected visual style.",
  "references": ["refs/hero.png"],
  "graders": ["character", "anatomy"],
  "pass_threshold": 0.7
}
```

Writes `qa_manifest.json` beside the images and exits non-zero if anything failed, so a CI job
or an agent loop can gate on `failed == 0`. The manifest keeps the `batch` / `spec` / `total` /
`passed` / `failed` / `images[].{file,status,issues}` shape used by hand-written manifests, and
adds per-grader scores alongside rather than in place of them.

Environment overrides: `GENAI_EVAL_MODEL` (default `claude-opus-5`), `GENAI_EVAL_EFFORT`
(default `low`), `GENAI_EVAL_WORKERS` (default `4`), `GENAI_EVAL_MAX_TOKENS` (default `4000`).

## Groundedness: does retrieval actually help, and by how much

A second axis, text claims rather than pixels. "Grounding beats model recall" is the easiest
thing in AI to assert and the rarest thing to measure.

```bash
genai-eval ground qwen3.5-9b-abliterated:latest --probes examples/groundedness_probes_gundam.json
```

Runs the same probe set twice against the same local model, once on bare recall and once with
reference text injected, and reports the difference. The judge scores atomic claims rather than
assigning a quality score, and never sees which arm produced an answer — told which run is the
grounded one, a judge will find the improvement it was told to expect.

**Why the delta and not an absolute hallucination rate.** An absolute rate depends entirely on
how hard the probes are, which makes it unfalsifiable across probe sets. The delta is the part
that survives a change of subject matter.

**Why a probe scores only if both arms answered.** An errored answer has no claims, so it used
to fall out of both the numerator and the denominator without a trace. When the bare arm
errored on a probe the grounded arm answered, the two rates were computed over different probe
populations — and on the test case now pinned in the suite, that reported a 42-point
improvement from a run where grounding changed nothing. Excluded probes stay in the manifest
and are counted in `probes_excluded`. `usable: false` marks a run where nothing scored, and the
CLI exits non-zero on it.

The manifest also counts answers that ran fine but asserted nothing. A model that says nothing
hallucinates nothing and scores a perfect zero, so an arm full of refusals is otherwise
indistinguishable from an arm that was right.

Needs a local [ollama](https://ollama.com) host (`OLLAMA_URL`, default `localhost:11434`) and
an `ANTHROPIC_API_KEY` for the judge. **Not yet validated against a human reviewer** — the same
caveat in Status applies here, and more sharply, since a probe set of three is a demo and not a
measurement.

## Tests

```bash
python -m unittest discover -s tests
```

41 tests, no API key needed and no network calls — the grader call is stubbed. They cover the
things that fail silently rather than loudly: unreadable images, malformed verdicts, truncated
responses, the pass/fail gate, manifest backward compatibility, and the prompt block ordering
that caching depends on.

A grader never raises. If it cannot produce a verdict it returns a critical failure, so one bad
file cannot take down a batch and an API error can never be mistaken for a pass.

## Three things the first real run taught us

Measured on a 3-image batch from a production pipeline, 12 grader calls.

**1. Prompt order is worth real money, but less than you'd hope.** Caching is a prefix match,
so reference images and rules must come *before* the image under review or nothing caches at
all. Fixing that took the cacheable prefix from 0 to 900 tokens. It is still only 900 tokens
against a 3,071-token generated image, because the thing you repeat is small and the thing that
varies is large. Ceiling for this workload is roughly a 23% saving, not the 60% the reordering
argument implies. Worth doing. Not worth overselling.

**2. Do not disable thinking to save money.** On Claude Opus 5, a model with thinking disabled
can emit a tool call as plain text — the turn succeeds, the call silently never runs, and a
forced-tool grader returns nothing while looking healthy. This harness keeps thinking on and
uses `effort: low` as the cost lever instead, and uses structured outputs rather than forced
tool use.

**3. A grader with a bad spec fails good images, confidently.** The first run returned 3/3 FAIL
with detailed, specific, entirely coherent findings — and a large share of them were artifacts
of a batch-level spec applied to shots it didn't describe. Characters were called "invented"
because their reference cards weren't passed. Shots were called off-prompt because the spec
described a different scene. The graders followed instructions correctly; the instructions were
wrong, and **nothing in the output distinguishes those two cases.** That is the entire argument
for the roadmap below: an unvalidated judge is not a quality gate, it is a confident opinion.

The same run also surfaced that the reference cards in use are 205×500 thumbnails — too coarse
to support judgments about jersey numbers or crest designs. The harness now warns about this
before a run instead of producing weak findings after one.

**4. Cache warm-up has to warm on an image that actually decodes.** The runner grades one image
first to write a cache entry per grader, then fans the rest out to read it. If that first image
is unreadable it fails before reaching the API, no entry is written, and the entire fan-out runs
cold — measured as a 0% hit rate on a batch that should have been 30%. The failure is invisible
in the results, because every image still gets graded correctly. It only shows up in the bill.

## Roadmap

- **v0.1 — graders + batch runner + manifest.** Done.
- **v0.2 — golden set.** ~150 images with human PASS/FAIL and issue tags, including known
  failures. Human-labeled, deliberately: labeling them with the same model the harness uses
  would make the validation circular and worthless.
- **v0.3 — judge validation.** Agreement rate, false-pass rate, false-fail rate, and Cohen's
  kappa per grader against the golden set. Grader prompts get tuned against these numbers.
- **v0.4 — regression runner.** Fixed prompt set across model versions, scored, diffed. Answers
  "did the new model release get worse at hands."
- **v0.5 — per-image specs.** The batch-level spec is the biggest known source of false
  failures (see #3 above).

## License

MIT
