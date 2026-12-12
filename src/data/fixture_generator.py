"""Generate labelled artificial images for software tests only."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw


def generate_artificial_fixtures(
    output_dir: str | Path,
    *,
    image_count: int = 6,
    seed: int = 7,
) -> Path:
    if image_count < 1:
        raise ValueError("image_count must be at least one.")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    randomizer = random.Random(seed)
    for index in range(image_count):
        image = Image.new(
            "RGB",
            (128, 96),
            (
                randomizer.randrange(40, 220),
                randomizer.randrange(40, 220),
                randomizer.randrange(40, 220),
            ),
        )
        draw = ImageDraw.Draw(image)
        draw.rectangle((16, 24, 110, 75), outline="white", width=3)
        draw.text((20, 42), "ARTIFICIAL TEST IMAGE", fill="white")
        image.save(root / f"fixture_{index:04d}_NOT_RESEARCH.png")

    (root / "NOT_SCIENTIFIC_DATA.txt").write_text(
        "These artificial images exist only for software testing.\n"
        "They are not wildlife photographs and must never be used as research evidence.\n",
        encoding="utf-8",
    )
    return root
