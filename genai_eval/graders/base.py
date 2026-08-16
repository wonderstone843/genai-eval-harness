"""Grader protocol and the single Claude call that runs one.

A grader scores ONE dimension of ONE image. Keeping them independent is the
whole point: a blended score hides which dimension is unreliable, and the
judge-validation step (measuring graders against human labels) needs to
attribute disagreement to a specific grader.
"""
import json
import os
from dataclasses import dataclass

import anthropic

from ..images import image_block

MODEL = os.environ.get("GENAI_EVAL_MODEL", "claude-opus-5")

# Thinking stays ON. On Claude Opus 5, disabling it can make the model emit a
# tool call as plain text (the call silently never runs) and leak <thinking>
# tags into output. Low effort is the cheap lever, not disabled thinking.
EFFORT = os.environ.get("GENAI_EVAL_EFFORT", "low")

# max_tokens caps thinking + response together, so leave headroom above the
# ~200 tokens a verdict actually needs.
MAX_TOKENS = int(os.environ.get("GENAI_EVAL_MAX_TOKENS", "4000"))

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "description": "0-100. 100 = no problems on this dimension."},
        "critical": {"type": "boolean", "description": "True if a stated hard rule was broken, regardless of score."},
        "issues": {"type": "array", "items": {"type": "string"},
                   "description": "One short, specific, verifiable problem per entry. Empty if none."},
        "notes": {"type": "string", "description": "One line explaining the score."},
    },
    "required": ["score", "critical", "issues", "notes"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Grader:
    name: str          # stable id, used in manifests and validation reports
    dimension: str     # human label
    prompt: str        # what this grader looks for; the only thing that varies


def _content(grader: Grader, spec, image_path: str) -> list:
    """Stable content first, volatile last, with a cache breakpoint between.

    Order matters: prompt caching is a prefix match, so the reference images and
    rules (identical for every image in a batch) must precede the generated
    image. Put the generated image first and nothing caches.
    """
    stable = [
        {"type": "text", "text":
            "You are a strict QA specialist reviewing an AI-generated image for a "
            "production pipeline. Judge ONLY the dimension described below; other "
            "problems are out of scope and must not affect your score.\n\n"
            f"DIMENSION — {grader.dimension}:\n{grader.prompt}"},
    ]
    if spec.spec:
        stable.append({"type": "text", "text": f"WHAT WAS REQUESTED:\n{spec.spec}"})
    if spec.rules:
        stable.append({"type": "text", "text": f"HARD RULES (breaking one is critical):\n{spec.rules}"})
    if spec.style:
        stable.append({"type": "text", "text": f"EXPECTED STYLE:\n{spec.style}"})

    refs = spec.existing_references()
    if refs:
        stable.append({"type": "text", "text": f"REFERENCE IMAGES ({len(refs)}) — the generated image must match these:"})
        for ref in refs:
            stable.append(image_block(ref))

    # Cache breakpoint on the last block that is identical across the batch.
    stable[-1] = {**stable[-1], "cache_control": {"type": "ephemeral"}}

    return stable + [
        {"type": "text", "text": f"GENERATED IMAGE TO REVIEW ({os.path.basename(image_path)}):"},
        image_block(image_path),
    ]


def run_grader(grader: Grader, spec, image_path: str, client=None) -> dict:
    """Score one image on one dimension. Returns a verdict dict.

    Never raises. A grader that cannot produce a verdict returns a critical
    failure instead, so one unreadable file cannot take down a whole batch.
    """
    client = client or anthropic.Anthropic()

    # Image decoding happens here, so a truncated or mislabelled file surfaces
    # as a failed image rather than an exception out of the thread pool.
    try:
        content = _content(grader, spec, image_path)
    except FileNotFoundError:
        return _error(grader, f"Image not found: {image_path}")
    except OSError as e:
        return _error(grader, f"Could not read image ({type(e).__name__}): {e}")

    try:
        msg = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            thinking={"type": "adaptive"},
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
            messages=[{"role": "user", "content": content}],
        )
    except anthropic.APIError as e:
        return _error(grader, f"API call failed: {e}")

    if msg.stop_reason == "refusal":
        return _error(grader, "Model declined to review this image.")
    if msg.stop_reason == "max_tokens":
        return _error(grader, "Verdict truncated at max_tokens; raise GENAI_EVAL_MAX_TOKENS.")

    text = next((b.text for b in msg.content if b.type == "text"), None)
    if not text:
        return _error(grader, f"No verdict returned (stop_reason={msg.stop_reason}).")
    try:
        data = json.loads(text)
        score, critical = data["score"], data["critical"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        return _error(grader, f"Malformed verdict ({type(e).__name__}): {text[:200]}")
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        return _error(grader, f"Verdict score was not a number: {score!r}")

    usage = msg.usage
    return {
        "grader": grader.name,
        "score": max(0, min(100, score)) / 100,
        "critical": bool(critical),
        "issues": list(data.get("issues") or []),
        "notes": data.get("notes", ""),
        "errored": False,
        "cache_read_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
        "cache_write_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
    }


def _error(grader: Grader, message: str) -> dict:
    """A failed grader call fails the image — it never silently passes."""
    return {
        "grader": grader.name, "score": 0.0, "critical": True,
        "issues": [message], "notes": message, "errored": True,
        "cache_read_tokens": 0, "cache_write_tokens": 0,
        "input_tokens": 0, "output_tokens": 0,
    }
