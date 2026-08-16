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
from .graders.base import _error as base_error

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


def run_batch(spec, images: list, progress=None, client=None) -> dict:
    """Grade every image on every grader. Returns {image_path: [verdict, ...]}.

    `client` is injectable so the batch logic can be tested without the API.
    """
    graders = graders_mod.resolve(spec.graders)
    client = client or anthropic.Anthropic()
    results = {img: [] for img in images}
    done = 0
    total = len(images) * len(graders)

    def grade(pair):
        image, grader = pair
        try:
            return image, run_grader(grader, spec, image, client=client)
        except Exception as e:  # noqa: BLE001 - one bad image must not kill the batch
            return image, base_error(grader, f"Unhandled {type(e).__name__}: {e}")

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

    # Warm one cache entry per grader, then fan out. The warm-up image has to be
    # one that actually decodes: if it errors it never reaches the API, no cache
    # entry is written, and the whole fan-out then runs cold.
    first = _first_decodable(images)
    rest = [i for i in images if i != first]
    if first is not None:
        drain([(first, g) for g in graders])
    drain([(img, g) for img in rest for g in graders])
    return results


def _first_decodable(images: list):
    """First image PIL can open, or None if none can."""
    from PIL import Image
    for path in images:
        try:
            with Image.open(path) as im:
                im.verify()
            return path
        except Exception:  # noqa: BLE001 - unreadable images are graded (and failed) later
            continue
    return None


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
