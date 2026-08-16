"""Built-in graders.

Each is one dimension, scored independently. The dimensions come from real
failure modes in production batches: character drift off the reference sheet,
anatomy slop, the requested action not being what rendered, and garbled
in-image text (jersey numbers, wordmarks, signage).
"""
from .base import Grader, run_grader, VERDICT_SCHEMA  # noqa: F401

CHARACTER = Grader(
    name="character",
    dimension="Character consistency",
    prompt=(
        "Compare every character against the reference images and the hard rules.\n"
        "- Face, hair, skin tone, outfit, and accessory colors must match the references.\n"
        "- A specific requested form must be the one that rendered. Models 'correct' unusual "
        "features back to normal; that correction is a failure, not a fix.\n"
        "- Identifying marks (logos, numbers, emblems) must be the ones specified. An invented "
        "logo or a duplicated number is a failure.\n"
        "Any visible drift from the references is critical. Ignore anatomy, framing, and text quality."
    ),
)

ANATOMY = Grader(
    name="anatomy",
    dimension="Anatomy and render quality",
    prompt=(
        "Look for generation artifacts.\n"
        "- Hands: count the fingers on every visible hand.\n"
        "- Faces: smeared, melted, asymmetric, or blurred faces. Face slop is always critical, "
        "even when the rest of the image is clean.\n"
        "- Limbs: extra, missing, fused, or impossibly bent limbs.\n"
        "- Duplicated or merged body parts, characters fused into scenery, melted backgrounds.\n"
        "Report the specific body part and what is wrong with it. Ignore character likeness, "
        "framing, and text."
    ),
)

ADHERENCE = Grader(
    name="adherence",
    dimension="Prompt adherence and composition",
    prompt=(
        "Check the image against what was requested.\n"
        "- Is the requested action actually depicted, with the right character doing it to the "
        "right target?\n"
        "- Panel count, camera angle, and framing as specified.\n"
        "- Aspect ratio and orientation as specified.\n"
        "- Every element that was asked for is present, and nothing major was invented.\n"
        "Ignore character likeness, anatomy artifacts, and text spelling."
    ),
)

TEXT_RENDERING = Grader(
    name="text",
    dimension="In-image text",
    prompt=(
        "Find every piece of text rendered inside the image: signage, wordmarks, jersey numbers, "
        "scoreboards, UI, labels.\n"
        "- Transcribe each one and say whether it is spelled correctly and legible.\n"
        "- Numbers must be the ones specified and must not be duplicated across characters.\n"
        "- Garbled, mirrored, or invented lettering is a failure.\n"
        "If the image contains no text at all, score 100 and say so. Ignore everything else."
    ),
)

BUILTIN = {g.name: g for g in (CHARACTER, ANATOMY, ADHERENCE, TEXT_RENDERING)}


def resolve(names) -> list:
    """Names to Grader objects. Empty/None means all built-ins."""
    if not names:
        return list(BUILTIN.values())
    missing = [n for n in names if n not in BUILTIN]
    if missing:
        raise ValueError(f"Unknown grader(s): {missing}. Available: {sorted(BUILTIN)}")
    return [BUILTIN[n] for n in names]
