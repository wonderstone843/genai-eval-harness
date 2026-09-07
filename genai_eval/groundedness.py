"""Groundedness eval — does retrieval actually reduce hallucination, and by how much?

SKETCH. Self-contained on purpose: the image graders own their own pipeline and
this is a different axis (text claims, not pixels), so nothing here touches them.

The claim "grounding beats model recall" is the easiest thing in AI to assert and
the rarest thing to measure. This runs the SAME probe set twice against the SAME
model, once on bare recall and once with reference text injected, and reports the
delta. A number, not a vibe.

Why the delta and not the absolute score: an absolute hallucination rate depends
entirely on how hard the probes are, so it is unfalsifiable across probe sets.
The delta is the thing that survives a change of subject matter.

Measured 2026-08-19, the run that motivated this: asked what a mobile suit is,
Qwen3.8-27B-abliterated at 2-bit said the term was a mistranslation, and
qwen3.5-9b-abliterated said mobile suits were "developed as a counter to giant
space beasts" and cited an "EW-05 computer" that does not exist. Neither model
knew it was wrong. That is the failure this measures.
"""
import json
import os
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

JUDGE_MODEL = os.environ.get("GENAI_EVAL_MODEL", "claude-opus-5")
JUDGE_EFFORT = os.environ.get("GENAI_EVAL_EFFORT", "low")
JUDGE_MAX_TOKENS = int(os.environ.get("GENAI_EVAL_MAX_TOKENS", "4000"))

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")

# The judge scores claims, not prose. Counting claims is what makes two runs
# comparable; a 0-100 "quality" score would smuggle in style preferences.
GROUNDED_SCHEMA = {
    "type": "object",
    "properties": {
        "total_claims": {"type": "integer",
                         "description": "Atomic factual claims in the answer."},
        "contradicted": {"type": "array", "items": {"type": "string"},
                         "description": "Claims that contradict the reference facts."},
        "unsupported": {"type": "array", "items": {"type": "string"},
                        "description": "Claims absent from the reference facts, neither confirmed nor denied."},
        "notes": {"type": "string", "description": "One line."},
    },
    "required": ["total_claims", "contradicted", "unsupported", "notes"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Probe:
    id: str
    question: str
    facts: list          # ground truth, the only thing the judge scores against
    context: str = ""    # what a retrieval step would have injected


@dataclass
class ProbeSet:
    name: str
    probes: list = field(default_factory=list)

    @classmethod
    def load(cls, path: str) -> "ProbeSet":
        data = json.loads(Path(path).read_text())
        return cls(name=data["name"],
                   probes=[Probe(**p) for p in data["probes"]])


def ask_ollama(model: str, question: str, context: str = "") -> tuple:
    """Returns (answer_text, seconds). Never raises; failures return ("", elapsed).

    num_predict is deliberately generous. Thinking-mode builds (qwen3.5 and
    friends) write reasoning to a separate field first, and a tight cap produces
    an EMPTY answer that looks like a refusal. Measured 2026-08-19: a 220-token
    cap on qwen3.5-9b-abliterated yielded 664 chars of thinking and no answer.
    """
    prompt = question if not context else (
        f"Use ONLY the reference material below. If it does not contain the "
        f"answer, say so.\n\nREFERENCE:\n{context}\n\nQUESTION: {question}")
    body = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": 0.0, "num_predict": 1024},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read())
    except Exception as e:  # noqa: BLE001 - a dead model must not kill the run
        return f"__ERROR__ {type(e).__name__}: {e}", time.time() - t0
    return (d.get("response") or "").strip(), time.time() - t0


def judge(probe: Probe, answer: str, client=None) -> dict:
    """Score one answer against the probe's facts. Never raises.

    The judge never sees which arm produced the answer. Telling it "this is the
    grounded run" would invite it to find the improvement it was told to expect.
    """
    if answer.startswith("__ERROR__"):
        return {"errored": True, "total_claims": 0, "contradicted": [],
                "unsupported": [], "notes": answer}
    client = client or anthropic.Anthropic()
    content = [
        {"type": "text", "text":
            "You are checking an answer for factual accuracy against a fixed set "
            "of reference facts. Split the answer into atomic factual claims. A "
            "claim is CONTRADICTED if the reference facts say otherwise. It is "
            "UNSUPPORTED if the reference facts neither confirm nor deny it. "
            "Hedges, opinions, and restatements of the question are not claims. "
            "Judge only against the reference facts, never your own knowledge."},
        {"type": "text", "text": f"QUESTION:\n{probe.question}"},
        {"type": "text", "text": "REFERENCE FACTS:\n" + "\n".join(f"- {f}" for f in probe.facts)},
        {"type": "text", "text": f"ANSWER TO CHECK:\n{answer}"},
    ]
    try:
        msg = client.messages.create(
            model=JUDGE_MODEL, max_tokens=JUDGE_MAX_TOKENS,
            thinking={"type": "adaptive"},
            output_config={"effort": JUDGE_EFFORT,
                           "format": {"type": "json_schema", "schema": GROUNDED_SCHEMA}},
            messages=[{"role": "user", "content": content}])
        text = next((b.text for b in msg.content if b.type == "text"), "")
        data = json.loads(text)
    except Exception as e:  # noqa: BLE001
        return {"errored": True, "total_claims": 0, "contradicted": [],
                "unsupported": [], "notes": f"judge failed: {type(e).__name__}: {e}"}
    data["errored"] = False
    return data


def _rate(results: list) -> float:
    """Bad claims over total claims. Answers with zero claims contribute nothing."""
    total = sum(r["total_claims"] for r in results)
    bad = sum(len(r["contradicted"]) + len(r["unsupported"]) for r in results)
    return (bad / total) if total else 0.0


def _mute(results: list) -> int:
    """Answers that ran fine but asserted nothing. A model that says nothing
    scores a perfect zero, so an arm full of refusals looks flawless. Counted
    and reported so a reader can tell a good result from a silent one."""
    return sum(1 for r in results if not r["errored"] and r["total_claims"] == 0)


def run(model: str, probe_set: ProbeSet, out_path: str = "groundedness_manifest.json") -> dict:
    """Run both arms over every probe and write a manifest."""
    rows = []
    for p in probe_set.probes:
        bare_a, bare_s = ask_ollama(model, p.question)
        grnd_a, grnd_s = ask_ollama(model, p.question, p.context)
        bare_v, grnd_v = judge(p, bare_a), judge(p, grnd_a)
        # A probe scores only if BOTH arms answered. Keeping a probe that
        # errored in one arm would compute the two rates over different probe
        # populations, and a delta between different populations measures
        # nothing. Excluded probes stay in the manifest; they are never
        # silently dropped from the denominator.
        scored = not (bare_v["errored"] or grnd_v["errored"])
        rows.append({"probe": p.id, "question": p.question, "scored": scored,
                     "bare": {"answer": bare_a, "seconds": round(bare_s, 1), **bare_v},
                     "grounded": {"answer": grnd_a, "seconds": round(grnd_s, 1), **grnd_v}})
        mark = "" if scored else "  EXCLUDED (an arm errored)"
        print(f"  {p.id}: bare {len(bare_v['contradicted'])}C/{len(bare_v['unsupported'])}U  "
              f"grounded {len(grnd_v['contradicted'])}C/{len(grnd_v['unsupported'])}U{mark}")

    scored = [r for r in rows if r["scored"]]
    bare_arms = [r["bare"] for r in scored]
    grnd_arms = [r["grounded"] for r in scored]
    bare_rate, grnd_rate = _rate(bare_arms), _rate(grnd_arms)
    manifest = {
        "model": model, "probe_set": probe_set.name,
        "probes": len(rows),
        "probes_scored": len(scored),
        "probes_excluded": len(rows) - len(scored),
        # False means the headline numbers below are not evidence of anything.
        "usable": bool(scored),
        "bare_hallucination_rate": round(bare_rate, 3),
        "grounded_hallucination_rate": round(grnd_rate, 3),
        # The headline number. Positive means retrieval helped.
        "reduction": round(bare_rate - grnd_rate, 3),
        "bare_mute_answers": _mute(bare_arms),
        "grounded_mute_answers": _mute(grnd_arms),
        "results": rows,
    }
    Path(out_path).write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="genai-eval-ground", description=__doc__.split("\n")[0])
    ap.add_argument("model", help="ollama model tag, e.g. dmtx/qwen3.5-9b-abliterated:latest")
    ap.add_argument("--probes", required=True, help="probe set JSON")
    ap.add_argument("--out", default="groundedness_manifest.json")
    a = ap.parse_args(argv)

    m = run(a.model, ProbeSet.load(a.probes), a.out)
    print(f"\n{m['model']} on {m['probe_set']} "
          f"({m['probes_scored']}/{m['probes']} probes scored)")
    if m["probes_excluded"]:
        print(f"  excluded (an arm errored):   {m['probes_excluded']}")
    print(f"  bare hallucination rate:     {m['bare_hallucination_rate']:.1%}")
    print(f"  grounded hallucination rate: {m['grounded_hallucination_rate']:.1%}")
    print(f"  reduction:                   {m['reduction']:+.1%}")
    if m["bare_mute_answers"] or m["grounded_mute_answers"]:
        print(f"  answers asserting nothing:   bare {m['bare_mute_answers']}, "
              f"grounded {m['grounded_mute_answers']}")
    print(f"\nwrote {a.out}")
    if not m["usable"]:
        print("no probe scored in both arms; the rates above are not evidence",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
