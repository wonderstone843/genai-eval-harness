"""Image loading + base64 encoding for the Claude vision API.

Resizes/recompresses so each image stays under the API's per-image limits.
Carried over from vision-qa-mcp, which uses the same encoding path.
"""
import base64
import io
from pathlib import Path

from PIL import Image

# Stay comfortably under the Claude vision per-image limits.
MAX_BYTES = 4 * 1024 * 1024  # 4 MB
MAX_DIMENSION = 2048         # longest side, in pixels


def encode_image(image_path: str) -> str:
    """Return a base64-encoded JPEG of the image, downscaled if needed."""
    with Image.open(Path(image_path)) as src:
        src.load()
        # Flatten transparency onto white so JPEG encoding is clean.
        if src.mode == "RGBA":
            img = Image.new("RGB", src.size, (255, 255, 255))
            img.paste(src, mask=src.split()[3])
        else:
            img = src.convert("RGB")

    # Limit the longest side.
    w, h = img.size
    if max(w, h) > MAX_DIMENSION:
        if w >= h:
            img = img.resize((MAX_DIMENSION, int(h * MAX_DIMENSION / w)), Image.Resampling.LANCZOS)
        else:
            img = img.resize((int(w * MAX_DIMENSION / h), MAX_DIMENSION), Image.Resampling.LANCZOS)

    # Encode, stepping quality down until under the byte budget.
    for quality in (90, 80, 70, 55, 40):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        if buf.tell() <= MAX_BYTES:
            break

    return base64.b64encode(buf.getvalue()).decode("utf-8")


def image_block(image_path: str) -> dict:
    """Build a Claude vision content block for an image path."""
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": encode_image(image_path),
        },
    }
