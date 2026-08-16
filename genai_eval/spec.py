"""What was asked for. Every grader scores an image against this.

A spec is the machine-readable version of the "load the spec first" step in the
verify-image-generation protocol: restate the request before looking at output.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path


# Below this, a reference is too coarse to support the judgments the character
# grader is asked to make (jersey numbers, crest shapes, exact colors).
MIN_REFERENCE_PX = 640


@dataclass
class BatchSpec:
    batch: str                          # batch id, e.g. "ep01_shots_2026-08-16"
    spec: str = ""                      # one-line restatement of the request
    rules: str = ""                     # character/form rules that must hold
    style: str = ""                     # expected visual style
    scene_type: str = "group"           # solo | battle | group | action | interview
    references: list = field(default_factory=list)   # reference image paths
    graders: list = field(default_factory=list)      # grader names; [] = all
    pass_threshold: float = 0.7

    @classmethod
    def load(cls, path: str) -> "BatchSpec":
        data = json.loads(Path(path).read_text())
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown spec fields: {sorted(unknown)}")
        return cls(**data)

    def existing_references(self) -> list:
        """Reference paths that actually exist, capped at 3 (API limit is 4 total)."""
        return [r for r in self.references if Path(r).exists()][:3]

    def reference_warnings(self) -> list:
        """Problems with the references that would make character grading unreliable.

        A grader asked to check jersey numbers and crest designs against a 200px
        thumbnail will still return confident findings — they just won't be
        trustworthy. Surface that before the run, not after.
        """
        from PIL import Image
        warnings = []
        for r in self.references:
            if not Path(r).exists():
                warnings.append(f"reference not found, ignored: {r}")
                continue
            with Image.open(r) as im:
                w, h = im.size
            if max(w, h) < MIN_REFERENCE_PX:
                warnings.append(
                    f"reference is only {w}x{h} ({Path(r).name}) — too small to judge "
                    f"numbers, crests, or fine color against; character findings will be weak")
        if len(self.references) > 3:
            warnings.append(f"{len(self.references)} references given; only the first 3 are sent")
        return warnings
