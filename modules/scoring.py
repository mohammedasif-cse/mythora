"""Calibrated, explainable evidence-scoring engine for Mythora."""

import math
from typing import Any

# Supplementary Gemini visual review carries lower weight than dedicated
# detection, compression analysis, and provenance signals.
DEFAULT_WEIGHTS: dict[str, float] = {
    "huggingface": 0.40,
    "ela": 0.25,
    "metadata": 0.20,
    "gemini": 0.15,
}

SIGNAL_LABELS: dict[str, str] = {
    "metadata": "Image Information",
    "ela": "Image Editing Analysis",
    "huggingface": "AI Generation Analysis",
    "gemini": "Supplementary Visual Review",
}


def _score_metadata(metadata_result: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize provenance findings onto a 0-100 trust-alignment scale."""
    if not metadata_result:
        return {
            "key": "metadata",
            "label": SIGNAL_LABELS["metadata"],
            "available": False,
            "score": None,
            "reason": "Image information could not be read and was excluded from weighting.",
        }

    indicators = metadata_result.get("indicators", {})
    integrity = indicators.get("integrity", "Stripped / Missing")
    avail_score = int(indicators.get("availability_score", 0))

    if integrity == "Consistent":
        score = min(92.0, 74.0 + avail_score * 4.5)
        reason = (
            f"Camera details and timestamps are internally consistent ({avail_score}/4 indicators present)."
        )
    elif integrity == "Modified Post-Capture":
        score = 62.0
        reason = "Modification date is later than capture date, consistent with normal saving or adjustment."
    elif integrity == "Edited / Software Tagged":
        score = 48.0
        reason = "Editing software was noted in file details; legitimate photos are often edited."
    elif integrity == "Stripped / Missing":
        # Missing EXIF must NEVER classify an image as AI-generated or fake.
        score = 50.0
        reason = (
            "No camera or date details were embedded. Missing metadata is treated as neutral "
            "(50/100), as screenshots and social media apps routinely strip it."
        )
    elif integrity == "Anomalous":
        score = 28.0
        reason = "File timestamps appear inconsistent (modified before capture)."
    elif integrity == "AI Tool Tagged":
        score = 10.0
        reason = "File metadata explicitly references an AI image-generation tool."
    else:
        score = 50.0
        reason = "Image information yielded an inconclusive signal."

    return {
        "key": "metadata",
        "label": SIGNAL_LABELS["metadata"],
        "available": True,
        "score": round(score, 1),
        "reason": reason,
    }


def _score_ela(ela_result: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize editing/compression findings onto a 0-100 trust-alignment scale."""
    if not ela_result:
        return {
            "key": "ela",
            "label": SIGNAL_LABELS["ela"],
            "available": False,
            "score": None,
            "reason": "Editing analysis was unavailable and excluded from weighting.",
        }

    explanation = ela_result.get("explanation", {})
    metrics = ela_result.get("metrics", {})
    pattern = explanation.get("pattern_label", "Broad Variance")
    elevated_count = int(metrics.get("elevated_tile_count", 0))

    if pattern == "Uniform Compression":
        score = 80.0
        reason = "Compression error levels are uniform across the image."
    elif pattern == "Broad Variance":
        score = 56.0
        reason = (
            "Broad compression differences appear across detailed areas—common with sharp textures, "
            "resizing, or non-JPEG formats."
        )
    elif pattern == "Localized Variance":
        score = max(32.0, 48.0 - min(16.0, elevated_count * 2.0))
        reason = (
            f"Found {elevated_count} localized area(s) with different compression levels; "
            "could reflect editing, though high-contrast edges can also cause this."
        )
    else:
        score = 50.0
        reason = "Compression analysis was inconclusive."

    return {
        "key": "ela",
        "label": SIGNAL_LABELS["ela"],
        "available": True,
        "score": round(score, 1),
        "reason": reason,
    }


def _score_ai_model(
    model_result: dict[str, Any] | None, key: str
) -> dict[str, Any]:
    """Normalize an AI detector output onto a 0-100 trust-alignment scale."""
    label = SIGNAL_LABELS[key]
    if not model_result or not model_result.get("available"):
        err = (model_result or {}).get("error") or "Check was unavailable."
        return {
            "key": key,
            "label": label,
            "available": False,
            "score": None,
            "reason": f"Excluded from scoring ({err})",
        }

    auth_prob = float(model_result.get("authentic_probability", 0.5))
    ai_prob = float(model_result.get("ai_probability", 0.5))
    score = max(0.0, min(100.0, auth_prob * 100.0))
    cls_name = model_result.get("classification", "Uncertain")

    reason = (
        f"Rated '{cls_name}' ({auth_prob * 100:.0f}% natural photo alignment vs. "
        f"{ai_prob * 100:.0f}% AI alignment)."
    )

    return {
        "key": key,
        "label": label,
        "available": True,
        "score": round(score, 1),
        "reason": reason,
    }


def compute_authenticity_score(
    metadata_result: dict[str, Any] | None = None,
    ela_result: dict[str, Any] | None = None,
    ai_result: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Combine independent evidence sources transparently into a calibrated assessment.

    Distinguishes individual model confidence from overall assessment confidence,
    and returns ``Inconclusive`` when evidence is weak, conflicting, or unavailable.
    """
    active_weights = dict(DEFAULT_WEIGHTS)
    if weights:
        for k, v in weights.items():
            if k in active_weights and v >= 0:
                active_weights[k] = float(v)

    hf_raw = (ai_result or {}).get("huggingface")
    gem_raw = (ai_result or {}).get("gemini")

    raw_signals = [
        _score_ai_model(hf_raw, "huggingface"),
        _score_ela(ela_result),
        _score_metadata(metadata_result),
        _score_ai_model(gem_raw, "gemini"),
    ]

    total_configured_weight = sum(active_weights.values()) or 1.0
    available_weight_sum = sum(
        active_weights[s["key"]]
        for s in raw_signals
        if s["available"] and active_weights[s["key"]] > 0
    )

    signals_out: list[dict[str, Any]] = []
    trust_score_acc = 0.0
    available_scores: list[float] = []

    for sig in raw_signals:
        key = sig["key"]
        base_w = active_weights[key]
        if sig["available"] and available_weight_sum > 0 and base_w > 0:
            eff_w = base_w / available_weight_sum
            contribution = float(sig["score"]) * eff_w
            trust_score_acc += contribution
            available_scores.append(float(sig["score"]))
        else:
            eff_w = 0.0
            contribution = 0.0

        signals_out.append(
            {
                **sig,
                "configured_weight": round(base_w, 3),
                "effective_weight": round(eff_w, 4),
                "contribution": round(contribution, 2),
            }
        )

    hf_ok = bool(hf_raw and hf_raw.get("available"))
    hf_cls = hf_raw.get("classification", "") if hf_ok else ""
    gem_ok = bool(gem_raw and gem_raw.get("available"))
    gem_cls = gem_raw.get("classification", "") if gem_ok else ""
    meta_integ = (metadata_result or {}).get("indicators", {}).get("integrity", "")
    sw_edited = bool((metadata_result or {}).get("software", {}).get("is_editing_software"))
    ela_pattern = (ela_result or {}).get("explanation", {}).get("pattern_label", "")

    if not available_scores:
        trust_score = 50.0
        coverage = 0.0
        signal_std = 0.0
        confidence = "Low"
        uncertainty = "High"
        uncertainty_level = "danger"
        show_score_percentage = False
        assessment = "Inconclusive"
        assessment_level = "neutral"
        summary = "No verification checks could be completed for this image."
    else:
        trust_score = round(max(0.0, min(100.0, trust_score_acc)), 1)
        coverage = available_weight_sum / total_configured_weight
        mean_s = sum(available_scores) / len(available_scores)
        variance = sum((s - mean_s) ** 2 for s in available_scores) / len(available_scores)
        signal_std = math.sqrt(variance)

        # Overall assessment confidence depends on both coverage and cross-signal agreement
        if coverage < 0.45 or signal_std > 25.0:
            confidence = "Low"
            uncertainty = "High"
            uncertainty_level = "danger"
        elif coverage < 0.75 or signal_std > 16.0:
            confidence = "Moderate"
            uncertainty = "Moderate"
            uncertainty_level = "warning"
        else:
            confidence = "High"
            uncertainty = "Low"
            uncertainty_level = "good"

        # Only show calibrated percentage when evidence coverage is meaningful
        show_score_percentage = coverage >= 0.40

        ai_flagged = (meta_integ == "AI Tool Tagged") or (hf_cls == "AI-Generated")
        ai_conflict = (
            hf_ok
            and gem_ok
            and (
                (hf_cls == "AI-Generated" and gem_cls == "Potentially Authentic")
                or (hf_cls == "Potentially Authentic" and gem_cls == "AI-Generated")
            )
        )

        if coverage < 0.40 or ai_conflict or signal_std > 26.0:
            assessment = "Inconclusive"
            assessment_level = "neutral"
            summary = (
                "Available signals are either too limited or conflict with one another to give a clear result. "
                "Automated detection is not always accurate."
            )
        elif ai_flagged:
            assessment = "Possible AI Generation"
            assessment_level = "danger"
            summary = (
                "Some signs suggest this image may have been generated using AI. "
                "However, automated detection is not always accurate and cannot guarantee authorship."
            )
        elif sw_edited or ela_pattern == "Localized Variance" or meta_integ == "Anomalous":
            assessment = "Possible Digital Editing"
            assessment_level = "warning"
            summary = (
                "Some signs suggest this image may have been edited or re-saved with photo software. "
                "Normal resizing, filters, or social media uploads can also cause similar patterns."
            )
        elif trust_score >= 68.0 and (hf_ok or coverage >= 0.60):
            assessment = "Likely Authentic"
            assessment_level = "good"
            summary = (
                "No strong signs of AI generation or manipulation were found across the completed checks. "
                "Keep in mind that automated analysis cannot guarantee authenticity."
            )
        else:
            assessment = "Inconclusive"
            assessment_level = "neutral"
            summary = (
                "Signals sit in a borderline range without strong evidence of either AI generation or camera origin."
            )

    return {
        "trust_score": trust_score,
        "show_score_percentage": show_score_percentage,
        "assessment": assessment,
        "assessment_level": assessment_level,
        "confidence": confidence,
        "uncertainty": uncertainty,
        "uncertainty_level": uncertainty_level,
        "coverage": round(coverage, 3),
        "signal_std": round(signal_std, 2),
        "summary": summary,
        "signals": signals_out,
    }
