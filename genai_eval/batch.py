"""Run every grader over every image and emit a manifest.

Two details that are easy to get wrong:

1. Cache warm-up. A cache entry is only readable once the request that wrote it
   has started responding, so firing all N images at once means every one of
   them pays full price. The first image is graded on its own to write one cache
   entry per grader; the rest then read those entries.

2. A grader that errors fails its image. Silently passing on an API error is how
   a QA gate stops being a gate.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from . import graders as graders_mod
from . import manifest as manifest_mod
from .graders.base import MODEL, run_grader

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MAX_WORKERS = int(os.environ.get("GENAI_EVAL_WORKERS", "4"))


def find_images(target: str) -> list:
    """A directory (non-recursive) or a single image path."""
    p = Path(target)
    if p.is_dir():
        return sorted(str(f) for f in p.iterdir()
                      if f.suffix.lower() in IMAGE_SUFFIXES and not f.name.startswith("."))
    if p.is_file():
        return [str(p)]
    raise FileNotFoundError(f"No such image or directory: {target}")


def run_batch(spec, images: list, progress=None) -> dict:
    """Grade every image on every grader. Returns {image_path: [verdict, ...]}."""
    graders = graders_mod.resolve(spec.graders)
    client = anthropic.Anthropic()
    results = {img: [] for img in images}
    done = 0
    total = len(images) * len(graders)

    def grade(pair):
        image, grader = pair
        return image, run_grader(grader, spec, image, client=client)

    def drain(pairs):
        nonlocal done
        if not pairs:
            return
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(pairs))) as pool:
            for image, verdict in pool.map(grade, pairs):
                results[image].append(verdict)
                done += 1
                if progress:
                    progress(done, total, image, verdict)

    # Warm one cache entry per grader on the first image, then fan out.
    first, rest = images[0], images[1:]
    drain([(first, g) for g in graders])
    drain([(img, g) for img in rest for g in graders])
    return results


def run(spec, target: str, out_path: str = None, progress=None) -> dict:
    images = find_images(target)
    if not images:
        raise ValueError(f"No images found in {target}")
    results = run_batch(spec, images, progress=progress)
    man = manifest_mod.build(spec, results, MODEL)
    out = out_path or str(Path(target if Path(target).is_dir() else Path(target).parent)
                          / "qa_manifest.json")
    manifest_mod.write(man, out)
    man["_path"] = out
    return man
