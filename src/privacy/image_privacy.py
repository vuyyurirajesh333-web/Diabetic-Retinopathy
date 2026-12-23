"""Remove hidden data (EXIF: date, place, camera, sometimes names) from a photo file."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

from PIL import ExifTags, Image


def hidden_data(data: bytes) -> Dict[str, str]:
    with Image.open(io.BytesIO(data)) as img:
        found = {ExifTags.TAGS.get(k, str(k)): str(v)[:80] for k, v in img.getexif().items()}
        found.update({k: str(v)[:80] for k, v in img.info.items() if isinstance(v, str)})
    return found


def strip_hidden_data(source: Path, target: Path) -> Path:
    """Save only the pixels, as PNG. Text printed on the picture itself is NOT removed."""
    with Image.open(source) as img:
        clean = Image.new("RGB", img.size)
        clean.paste(img.convert("RGB"))
    target = Path(target).with_suffix(".png")
    clean.save(target)
    return target
