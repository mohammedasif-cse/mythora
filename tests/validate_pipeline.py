"""Validation suite for Mythora detection, scoring, and verdict pipeline."""

from io import BytesIO
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from modules.ai_detector import _run_hf_detector
from modules.ela import run_ela
from modules.metadata import extract_metadata
from modules.scoring import (
    VERDICT_AI,
    VERDICT_AUTHENTIC,
    VERDICT_INCONCLUSIVE,
    compute_authenticity_score,
)


def _make_natural_photo(seed: int, size: tuple[int, int] = (640, 480)) -> Image.Image:
    """Create a synthetic natural-texture photo with realistic camera EXIF."""
    rng = np.random.default_rng(seed)
    w, h = size
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    base = np.stack(
        [
            80 + 90 * x + 40 * np.sin(6 * y),
            100 + 70 * y + 30 * np.cos(5 * x),
            90 + 60 * (1 - x) + 20 * np.sin(3 * y),
        ],
        axis=-1,
    )
    noise = rng.normal(0, 8.0, size=(h, w, 3))
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    exif = Image.Exif()
    exif[0x010F] = "Canon"
    exif[0x0110] = "Canon EOS R6"
    exif[0x0132] = "2026:05:10 14:22:10"
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92, exif=exif)
    buf.seek(0)
    return Image.open(buf).copy()


def _make_ai_image(seed: int, with_ai_tag: bool = True) -> Image.Image:
    """Create a synthetic smooth-gradient image representing AI-generated output."""
    rng = random.Random(seed)
    w, h = 512, 512
    x = np.linspace(0, 2 * np.pi, w)[None, :]
    y = np.linspace(0, 2 * np.pi, h)[:, None]
    arr = np.stack(
        [
            127 + 100 * np.sin(x * rng.uniform(1.5, 3.0) + y),
            127 + 100 * np.cos(y * rng.uniform(1.5, 3.0) + 0.2 * x),
            127 + 90 * np.sin((x + y) * 1.5),
        ],
        axis=-1,
    ).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if with_ai_tag:
        exif = Image.Exif()
        exif[0x0131] = "Stable Diffusion XL"
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=95, exif=exif)
        buf.seek(0)
        return Image.open(buf).copy()
    return img


def _make_edited_photo(seed: int) -> Image.Image:
    """Create a camera photo with Photoshop tag and a localized spliced patch."""
    base = _make_natural_photo(seed)
    draw = ImageDraw.Draw(base)
    draw.rectangle([180, 140, 320, 260], fill=(230, 80, 40))
    exif = Image.Exif()
    exif[0x010F] = "Sony"
    exif[0x0110] = "ILCE-7M4"
    exif[0x0131] = "Adobe Photoshop 25.0"
    exif[0x0132] = "2026:06:01 10:15:00"
    buf = BytesIO()
    base.save(buf, format="JPEG", quality=88, exif=exif)
    buf.seek(0)
    return Image.open(buf).copy()


def _make_screenshot(seed: int) -> Image.Image:
    """Create a PNG UI-style screenshot without EXIF."""
    img = Image.new("RGB", (800, 500), (241, 243, 230))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 770, 90], fill=(66, 86, 58))
    draw.rectangle([30, 120, 380, 440], fill=(255, 253, 247), outline=(201, 217, 169), width=2)
    draw.rectangle([410, 120, 770, 440], fill=(232, 121, 62))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return Image.open(buf).copy()


def _make_compressed_resized(seed: int) -> Image.Image:
    """Create a resized, heavily recompressed (Q45) photo with stripped EXIF."""
    base = _make_natural_photo(seed, size=(1024, 768))
    base.thumbnail((512, 384), Image.Resampling.LANCZOS)
    buf = BytesIO()
    base.save(buf, format="JPEG", quality=45)
    buf.seek(0)
    return Image.open(buf).copy()


def run_validation() -> None:
    dataset: list[tuple[str, str, Image.Image]] = []
    for s in (1, 2, 3):
        dataset.append(("genuine_camera", "authentic", _make_natural_photo(s)))
        dataset.append(("ai_tagged", "ai", _make_ai_image(s, with_ai_tag=True)))
        dataset.append(("edited_photo", "authentic", _make_edited_photo(s + 10)))
        dataset.append(("screenshot", "authentic", _make_screenshot(s + 20)))
        dataset.append(("compressed_resized", "authentic", _make_compressed_resized(s + 30)))

    category_stats: dict[str, dict[str, int]] = {}
    tp = fp = tn = fn = inc = 0

    for cat, truth, img in dataset:
        meta = extract_metadata(img)
        ela = run_ela(img)
        hf_res = _run_hf_detector(img)
        scoring = compute_authenticity_score(
            metadata_result=meta,
            ela_result=ela,
            ai_result={"huggingface": hf_res, "gemini": {"available": False}},
        )
        verdict = scoring["assessment"]

        bucket = category_stats.setdefault(cat, {"authentic": 0, "ai": 0, "inconclusive": 0})
        if verdict == VERDICT_AUTHENTIC:
            bucket["authentic"] += 1
        elif verdict == VERDICT_AI:
            bucket["ai"] += 1
        else:
            bucket["inconclusive"] += 1

        if verdict == VERDICT_INCONCLUSIVE:
            inc += 1
        elif truth == "ai":
            if verdict == VERDICT_AI:
                tp += 1
            else:
                fn += 1
        else:
            if verdict == VERDICT_AUTHENTIC:
                tn += 1
            else:
                fp += 1

    print("=== Category Breakdown ===")
    for cat, counts in category_stats.items():
        print(f"{cat:20s} -> {counts}")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    print("\n=== Decisive Verdict Metrics (excluding INCONCLUSIVE) ===")
    print(f"TP={tp} FP={fp} TN={tn} FN={fn} INCONCLUSIVE={inc}")
    print(f"Precision={precision:.3f} Recall={recall:.3f} FPR={fpr:.3f} FNR={fnr:.3f}")


if __name__ == "__main__":
    run_validation()
