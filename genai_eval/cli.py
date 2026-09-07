"""genai-eval — run the graders over a batch and write qa_manifest.json.

    genai-eval run IMAGES_DIR --spec spec.json
    genai-eval graders
    genai-eval ground MODEL --probes probes.json
"""
import argparse
import json
import sys

from . import graders as graders_mod
from . import batch
from .manifest import summarize
from .spec import BatchSpec


def _progress(done, total, image, verdict):
    mark = "!" if verdict["critical"] else "."
    print(f"\r  [{done}/{total}] {mark}", end="", flush=True, file=sys.stderr)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="genai-eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="grade a batch of images")
    run.add_argument("images", help="directory of images, or a single image")
    run.add_argument("--spec", required=True, help="path to a batch spec JSON file")
    run.add_argument("--out", help="manifest path (default: qa_manifest.json beside the images)")
    run.add_argument("--quiet", action="store_true")

    sub.add_parser("graders", help="list built-in graders")

    ground = sub.add_parser("ground", help="measure whether grounding reduces hallucination")
    ground.add_argument("model", help="ollama model tag, e.g. qwen3.5-9b-abliterated:latest")
    ground.add_argument("--probes", required=True, help="probe set JSON")
    ground.add_argument("--out", default="groundedness_manifest.json")

    args = parser.parse_args(argv)

    if args.cmd == "graders":
        for name, g in sorted(graders_mod.BUILTIN.items()):
            print(f"{name:<12} {g.dimension}")
        return 0

    if args.cmd == "ground":
        # Imported here so `graders` and `run` do not pay for it, and so a
        # missing ollama host only affects the subcommand that needs one.
        from . import groundedness
        return groundedness.main([args.model, "--probes", args.probes, "--out", args.out])

    try:
        spec = BatchSpec.load(args.spec)
        for w in spec.reference_warnings():
            print(f"warning: {w}", file=sys.stderr)
        man = batch.run(spec, args.images, out_path=args.out,
                        progress=None if args.quiet else _progress)
    except FileNotFoundError as e:
        print(f"error: {e.filename or e}", file=sys.stderr)
        return 2
    except (ValueError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted; no manifest written", file=sys.stderr)
        return 130
    if not args.quiet:
        print(file=sys.stderr)
    print(summarize(man))
    print(f"\nmanifest: {man['_path']}")
    # Non-zero exit when the batch is not clean, so a /goal loop or CI can gate on it.
    return 1 if man["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
