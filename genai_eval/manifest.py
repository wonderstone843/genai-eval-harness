"""qa_manifest.json — the machine-checkable batch verdict.

Deliberately backward compatible with the manifests the verify-image-generation
skill already writes by hand: `batch`, `spec`, `total`, `passed`, `failed`, and
`images[].{file,status,issues}` keep their existing shape and meaning, so
existing /goal stop conditions ("failed == 0") keep working unchanged. Per-grader
detail is added alongside, never in place of, those fields.
"""
import json
from datetime import datetime, timezone
from pathlib import Path


def build(spec, results: dict, model: str) -> dict:
    """results: {image_path: [verdict, ...]} — one verdict per grader."""
    images = []
    for path in sorted(results):
        verdicts = results[path]
        scores = {v["grader"]: round(v["score"], 3) for v in verdicts}
        overall = sum(scores.values()) / len(scores) if scores else 0.0
        has_critical = any(v["critical"] for v in verdicts)
        passed = overall >= spec.pass_threshold and not has_critical

        # Flat strings, prefixed with the grader that raised them — this is the
        # `issues` field the existing manifests use, so it stays human-readable.
        issues = [f"[{v['grader']}] {i}" for v in verdicts for i in v["issues"]]

        entry = {
            "file": Path(path).name,
            "status": "PASS" if passed else "FAIL",
            "overall_score": round(overall, 3),
            "scores": scores,
            "critical": sorted({v["grader"] for v in verdicts if v["critical"]}),
        }
        if issues:
            entry["issues"] = issues
        if any(v["errored"] for v in verdicts):
            entry["errored"] = True
        images.append(entry)

    failed = sum(1 for i in images if i["status"] == "FAIL")
    usage = _usage(results)
    return {
        "batch": spec.batch,
        "spec": spec.spec,
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pass_threshold": spec.pass_threshold,
        "graders": sorted({v["grader"] for vs in results.values() for v in vs}),
        "total": len(images),
        "passed": len(images) - failed,
        "failed": failed,
        "usage": usage,
        "images": images,
    }


def _usage(results: dict) -> dict:
    keys = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
    totals = {k: sum(v[k] for vs in results.values() for v in vs) for k in keys}
    billable = totals["input_tokens"] + totals["cache_read_tokens"] + totals["cache_write_tokens"]
    totals["cache_hit_rate"] = round(totals["cache_read_tokens"] / billable, 3) if billable else 0.0
    totals["calls"] = sum(len(vs) for vs in results.values())
    return totals


def write(manifest: dict, path: str) -> None:
    Path(path).write_text(json.dumps(manifest, indent=2) + "\n")


def summarize(manifest: dict) -> str:
    """Failures first — the report leads with what is still wrong."""
    lines = [f"{manifest['passed']}/{manifest['total']} passed "
             f"({manifest['failed']} failed) — {manifest['batch']}"]
    for img in manifest["images"]:
        if img["status"] == "FAIL":
            lines.append(f"  FAIL {img['file']}  score={img['overall_score']}")
            for issue in img.get("issues", []):
                lines.append(f"        {issue}")
    u = manifest["usage"]
    lines.append(f"  {u['calls']} grader calls · cache hit rate {u['cache_hit_rate']:.0%} "
                 f"· {u['input_tokens']:,} uncached in / {u['cache_read_tokens']:,} cached in "
                 f"/ {u['output_tokens']:,} out")
    return "\n".join(lines)
