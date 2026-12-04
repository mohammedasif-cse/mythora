"""Error Level Analysis (ELA) forensic module for Mythora.

All image recompression is performed strictly in memory using ``io.BytesIO`` so
uploaded user assets are never written to disk as temporary files.
"""

from io import BytesIO
import math
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageOps, ImageStat

# Forensic heatmap gradient stops: (position 0..255, (R, G, B))
_HEATMAP_STOPS: list[tuple[int, tuple[int, int, int]]] = [
    (0, (7, 11, 20)),        # Deep background navy
    (48, (49, 46, 129)),     # Indigo
    (110, (6, 182, 212)),    # Cyan
    (175, (245, 158, 11)),   # Amber
    (225, (239, 68, 68)),    # Crimson
    (255, (255, 255, 255)),  # Peak white
]


def _build_heatmap_lut() -> list[int]:
    """Build a 768-entry RGB lookup table for Pillow's Image.point()."""
    r_lut = [0] * 256
    g_lut = [0] * 256
    b_lut = [0] * 256

    for idx in range(len(_HEATMAP_STOPS) - 1):
        pos_a, col_a = _HEATMAP_STOPS[idx]
        pos_b, col_b = _HEATMAP_STOPS[idx + 1]
        span = max(1, pos_b - pos_a)
        for v in range(pos_a, pos_b + 1):
            t = (v - pos_a) / span
            r_lut[v] = int(round(col_a[0] + (col_b[0] - col_a[0]) * t))
            g_lut[v] = int(round(col_a[1] + (col_b[1] - col_a[1]) * t))
            b_lut[v] = int(round(col_a[2] + (col_b[2] - col_a[2]) * t))

    return r_lut + g_lut + b_lut


_HEATMAP_LUT = _build_heatmap_lut()


def _prepare_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL Image mode safely to RGB for JPEG recompression."""
    if image.mode == "RGB":
        return image.copy()
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (15, 23, 42))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return image.convert("RGB")


def _describe_region(row: int, col: int, grid_size: int) -> str:
    """Map grid coordinates to a human-readable spatial region label."""
    v_pos = "Top" if row < grid_size / 3 else ("Bottom" if row >= 2 * grid_size / 3 else "Middle")
    h_pos = "Left" if col < grid_size / 3 else ("Right" if col >= 2 * grid_size / 3 else "Center")
    if v_pos == "Middle" and h_pos == "Center":
        return "Center"
    return f"{v_pos}-{h_pos}"


def _analyze_compression_grid(
    raw_diff: Image.Image, grid_size: int = 8
) -> dict[str, Any]:
    """Inspect spatial compression variance across an N x N tile grid."""
    width, height = raw_diff.size
    gray = ImageOps.grayscale(raw_diff)
    global_stat = ImageStat.Stat(gray)
    global_mean = float(global_stat.mean[0])
    global_std = float(global_stat.stddev[0])
    global_max = float(global_stat.extrema[0][1])

    if width < grid_size * 4 or height < grid_size * 4:
        return {
            "global_mean": global_mean,
            "global_std": global_std,
            "global_max": global_max,
            "elevated_boxes": [],
            "elevated_regions": [],
            "elevated_ratio": 0.0,
            "tile_std": 0.0,
        }

    tile_w = width / grid_size
    tile_h = height / grid_size
    tile_means: list[tuple[int, int, tuple[int, int, int, int], float]] = []

    for r in range(grid_size):
        for c in range(grid_size):
            x0 = int(round(c * tile_w))
            y0 = int(round(r * tile_h))
            x1 = int(round((c + 1) * tile_w))
            y1 = int(round((r + 1) * tile_h))
            if x1 <= x0 or y1 <= y0:
                continue
            tile = gray.crop((x0, y0, x1, y1))
            t_mean = float(ImageStat.Stat(tile).mean[0])
            tile_means.append((r, c, (x0, y0, x1, y1), t_mean))

    if not tile_means:
        return {
            "global_mean": global_mean,
            "global_std": global_std,
            "global_max": global_max,
            "elevated_boxes": [],
            "elevated_regions": [],
            "elevated_ratio": 0.0,
            "tile_std": 0.0,
        }

    mean_of_tiles = sum(item[3] for item in tile_means) / len(tile_means)
    variance = sum((item[3] - mean_of_tiles) ** 2 for item in tile_means) / len(tile_means)
    tile_std = math.sqrt(variance)

    # Flag tiles significantly above the image's own baseline error
    threshold = max(mean_of_tiles + 1.75 * tile_std, mean_of_tiles * 1.65, 2.5)
    elevated = [item for item in tile_means if item[3] > threshold]

    elevated_boxes = [item[2] for item in elevated]
    elevated_regions = list(
        dict.fromkeys(_describe_region(item[0], item[1], grid_size) for item in elevated)
    )
    elevated_ratio = len(elevated) / len(tile_means)

    return {
        "global_mean": global_mean,
        "global_std": global_std,
        "global_max": global_max,
        "elevated_boxes": elevated_boxes,
        "elevated_regions": elevated_regions,
        "elevated_ratio": elevated_ratio,
        "tile_std": tile_std,
    }


def _draw_region_highlights(
    image: Image.Image, boxes: list[tuple[int, int, int, int]]
) -> Image.Image:
    """Draw subtle highlight frames around statistically elevated compression tiles."""
    if not boxes:
        return image

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    stroke_w = max(2, min(annotated.size) // 240)
    for x0, y0, x1, y1 in boxes:
        draw.rectangle(
            [x0 + 1, y0 + 1, max(x0 + 2, x1 - 1), max(y0 + 2, y1 - 1)],
            outline=(56, 189, 248),
            width=stroke_w,
        )
    return annotated


def _build_explanation(
    stats: dict[str, Any],
    source_format: str | None,
    quality: int,
    scale: int,
) -> dict[str, Any]:
    """Generate non-conclusive, technically grounded ELA observations."""
    elevated_count = len(stats["elevated_boxes"])
    elevated_ratio = stats["elevated_ratio"]
    global_mean = stats["global_mean"]
    tile_std = stats["tile_std"]
    regions = stats["elevated_regions"]

    if elevated_count == 0 and tile_std < 1.5:
        pattern_label = "Uniform Compression"
        pattern_level = "good"
        summary = (
            "Error levels appear relatively uniform across the image at the selected "
            f"recompression quality ({quality}%)."
        )
    elif elevated_ratio <= 0.16 and elevated_count > 0:
        pattern_label = "Localized Variance"
        pattern_level = "warning"
        region_text = ", ".join(regions[:4])
        summary = (
            f"Detected {elevated_count} localized grid region(s) with higher compression "
            f"error than the image baseline (concentrated near: {region_text})."
        )
    else:
        pattern_label = "Broad Variance"
        pattern_level = "neutral"
        summary = (
            "Compression error varies noticeably across multiple areas of the image, "
            "which commonly reflects high-detail textures, sharp edges, or prior re-encoding."
        )

    notes = [
        summary,
        (
            f"Measured global mean error is {global_mean:.2f} (max {stats['global_max']:.0f}, "
            f"spatial tile std dev {tile_std:.2f}) at quality {quality}% and {scale}x amplification."
        ),
    ]

    fmt_upper = (source_format or "").upper()
    if fmt_upper in ("PNG", "WEBP"):
        notes.append(
            f"Note: The uploaded file is {fmt_upper}. Because {fmt_upper} uses different "
            "compression mechanics than JPEG, ELA responses primarily reflect edge/detail "
            "sensitivity during JPEG recompression rather than prior JPEG block history."
        )

    notes.append(
        "Important: ELA is an exploratory indicator, not conclusive proof of tampering. "
        "High-contrast edges, fine textures, text overlays, and social-media re-compression "
        "naturally produce brighter regions."
    )

    return {
        "pattern_label": pattern_label,
        "pattern_level": pattern_level,
        "notes": notes,
    }


def run_ela(
    image: Image.Image,
    quality: int = 90,
    scale: int = 15,
    highlight_regions: bool = True,
) -> dict[str, Any]:
    """Perform in-memory Error Level Analysis on a PIL Image.

    Args:
        image: Opened PIL Image instance.
        quality: JPEG recompression quality level (50-98).
        scale: Error amplification multiplier (1-50).
        highlight_regions: Whether to draw bounding frames on elevated tiles.

    Returns:
        Dictionary with original RGB image, amplified ELA image, colorized heatmap,
        compression statistics, and non-conclusive technical findings.
    """
    clamped_quality = max(10, min(98, int(quality)))
    clamped_scale = max(1, min(50, int(scale)))

    rgb_image = _prepare_rgb(image)

    # Recompress strictly in-memory via BytesIO
    buffer = BytesIO()
    try:
        rgb_image.save(buffer, format="JPEG", quality=clamped_quality)
        buffer.seek(0)
        with Image.open(buffer) as recompressed:
            recompressed_rgb = recompressed.convert("RGB")
    finally:
        buffer.close()

    raw_diff = ImageChops.difference(rgb_image, recompressed_rgb)

    # Amplified raw ELA image
    amplified_ela = raw_diff.point(
        lambda px: min(255, int(px * clamped_scale))
    )

    # Colorized forensic heatmap
    amplified_gray = ImageOps.grayscale(amplified_ela)
    heatmap = amplified_gray.convert("RGB").point(_HEATMAP_LUT)

    stats = _analyze_compression_grid(raw_diff, grid_size=8)

    if highlight_regions and stats["elevated_boxes"]:
        heatmap_display = _draw_region_highlights(heatmap, stats["elevated_boxes"])
        ela_display = _draw_region_highlights(amplified_ela, stats["elevated_boxes"])
    else:
        heatmap_display = heatmap
        ela_display = amplified_ela

    explanation = _build_explanation(
        stats=stats,
        source_format=getattr(image, "format", None),
        quality=clamped_quality,
        scale=clamped_scale,
    )

    return {
        "original_rgb": rgb_image,
        "ela_image": ela_display,
        "ela_heatmap": heatmap_display,
        "parameters": {
            "quality": clamped_quality,
            "scale": clamped_scale,
            "highlight_regions": highlight_regions,
        },
        "metrics": {
            "global_mean_error": round(stats["global_mean"], 2),
            "global_std_error": round(stats["global_std"], 2),
            "global_max_error": round(stats["global_max"], 2),
            "tile_std_error": round(stats["tile_std"], 2),
            "elevated_tile_count": len(stats["elevated_boxes"]),
            "elevated_regions": stats["elevated_regions"],
        },
        "explanation": explanation,
    }
