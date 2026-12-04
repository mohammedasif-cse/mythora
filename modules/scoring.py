"""Transparent, evidence-based scoring and verdict engine for Mythora."""

import math
from typing import Any

# Weights reflect independence and relevance to AI-vs-Authentic detection:
# - Primary AI classifier carries the highest weight.
# - Supplementary Gemini visual review and camera metadata carry moderate weight.
# - ELA carries low weight for AI-vs-Authentic because uniform ELA occurs in
#   both AI images and camera originals, while variance occurs in normal edits/resizes.
DEFAULT_WEIGHTS: dict[str, float] = {
    "huggingface": 0.50,
    "metadata": 0.20,
    "gemini": 0.20,
    "ela": 0.10,
}

# Heuristic decision thresholds (experimental indicators, not statistically calibrated).
DEFAULT_THRESHOLDS: dict[str, float] = {
    # Minimum fraction of configured signal weight required for a decisive verdict.
    "min_coverage": 0.50,
    # Coverage required for "Strong" evidence strength.
    "strong_coverage": 0.70,
    # Cross-signal standard deviation above which evidence is treated as conflicting.
    "max_signal_std": 26.0,
    # Minimum weighted indicator score for LIKELY AUTHENTIC.
    "authentic_min_score": 65.0,
    # Maximum weighted indicator score for LIKELY AI-GENERATED.
    "ai_max_score": 42.0,
    # Minimum single-model AI score required when Gemini corroboration is unavailable.
    "single_model_ai_min_prob": 0.85,
    # Score cutoffs for "Strong" evidence strength.
    "strong_authentic_score": 74.0,
    "strong_ai_score": 30.0,
}

SIGNAL_LABELS: dict[str, str] = {
    "huggingface": "AI Generation Analysis",
    "metadata": "Image Information",
    "gemini": "Supplementary Visual Review",
    "ela": "Image Editing Analysis",
}

VERDICT_AUTHENTIC = "LIKELY AUTHENTIC"
VERDICT_AI = "LIKELY AI-GENERATED"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE"


def _score_metadata(metadata_result: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize provenance findings onto a 0-100 indicator scale (50 = neutral)."""
    if not metadata_result:
        return {
            "key": "metadata",
            "label": SIGNAL_LABELS["metadata"],
            "available": False,
            "score": None,
            "direction": "unavailable",
            "reason": "Image information could not be read and was excluded.",
        }

    indicators = metadata_result.get("indicators", {})
    integrity = indicators.get("integrity", "Stripped / Missing")
    camera = metadata_result.get("camera", {})
    has_camera = bool(camera.get("make") or camera.get("model"))
    avail_score = int(indicators.get("availability_score", 0))

    if integrity == "AI Tool Tagged":
        score = 5.0
        direction = "ai"
        reason = "File metadata explicitly references an AI image-generation tool."
    elif integrity == "Consistent" and has_camera:
        score = min(90.0, 76.0 + avail_score * 3.5)
        direction = "authentic"
        reason = (
            f"Consistent camera hardware and capture-date metadata found ({camera.get('display')})."
        )
    elif integrity in ("Modified Post-Capture", "Edited / Software Tagged"):
        score = 55.0
        direction = "neutral"
        reason = (
            "Editing software or post-capture saving was recorded; common in genuine edited photos."
        )
    elif integrity == "Anomalous":
        score = 42.0
        direction = "cautious"
        reason = "Capture/modification timestamps are out of order, which reduces metadata reliability."
    else:
        # Stripped / Missing EXIF is strictly neutral (never treated as AI-generated).
        score = 50.0
        direction = "neutral"
        reason = (
            "No camera or date metadata was found (neutral 50/100; common in screenshots, "
            "social media downloads, and AI images alike)."
        )

    return {
        "key": "metadata",
        "label": SIGNAL_LABELS["metadata"],
        "available": True,
        "score": round(score, 1),
        "direction": direction,
        "reason": reason,
    }


def _score_ela(ela_result: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize ELA findings onto a 0-100 scale without rewarding AI images."""
    if not ela_result:
        return {
            "key": "ela",
            "label": SIGNAL_LABELS["ela"],
            "available": False,
            "score": None,
            "direction": "unavailable",
            "reason": "Editing analysis was unavailable and excluded.",
        }

    explanation = ela_result.get("explanation", {})
    metrics = ela_result.get("metrics", {})
    pattern = explanation.get("pattern_label", "Broad Variance")
    elevated_count = int(metrics.get("elevated_tile_count", 0))

    if pattern == "Uniform Compression":
        # Uniform ELA occurs in BOTH real camera photos and single-pass AI images.
        score = 52.0
        direction = "neutral"
        reason = (
            "Compression error levels are uniform (neutral for AI vs. camera origin, as both "
            "unmodified photos and AI images typically have uniform compression)."
        )
    elif pattern == "Localized Variance":
        score = 42.0
        direction = "cautious"
        reason = (
            f"Detected {elevated_count} localized area(s) with different compression levels; "
            "may indicate editing, sharp edges, or resizing, not proof of AI generation."
        )
    else:
        score = 50.0
        direction = "neutral"
        reason = (
            "Normal compression variations across textures or non-JPEG format (neutral 50/100)."
        )

    return {
        "key": "ela",
        "label": SIGNAL_LABELS["ela"],
        "available": True,
        "score": round(score, 1),
        "direction": direction,
        "reason": reason,
    }


def _score_ai_model(
    model_result: dict[str, Any] | None, key: str
) -> dict[str, Any]:
    """Normalize an AI model output onto a 0-100 authentic-alignment scale."""
    label = SIGNAL_LABELS[key]
    if not model_result or not model_result.get("available"):
        err = (model_result or {}).get("error") or "Check was unavailable."
        return {
            "key": key,
            "label": label,
            "available": False,
            "score": None,
            "direction": "unavailable",
            "reason": f"Excluded from scoring ({err})",
        }

    auth_prob = float(model_result.get("authentic_probability", 0.5))
    ai_prob = float(model_result.get("ai_probability", 0.5))
    uncertainty = model_result.get("uncertainty", "Moderate")
    cls_name = model_result.get("classification", "Uncertain / Borderline")

    raw_score = max(0.0, min(100.0, auth_prob * 100.0))
    # Dampen extreme scores toward neutral 50 when the model itself reports High uncertainty
    if uncertainty == "High":
        score = 50.0 + (raw_score - 50.0) * 0.45
    elif uncertainty == "Moderate":
        score = 50.0 + (raw_score - 50.0) * 0.80
    else:
        score = raw_score

    if "AI-Generated" in cls_name:
        direction = "ai"
    elif "Authentic" in cls_name:
        direction = "authentic"
    else:
        direction = "neutral"

    reason = (
        f"Rated '{cls_name}' (experimental indicator: {auth_prob * 100:.0f}% authentic alignment "
        f"vs. {ai_prob * 100:.0f}% AI alignment; {uncertainty.lower()} uncertainty)."
    )

    return {
        "key": key,
        "label": label,
        "available": True,
        "score": round(score, 1),
        "direction": direction,
        "reason": reason,
    }


def compute_authenticity_score(
    metadata_result: dict[str, Any] | None = None,
    ela_result: dict[str, Any] | None = None,
    ai_result: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Combine independent evidence sources into one of three transparent verdicts."""
    active_weights = dict(DEFAULT_WEIGHTS)
    if weights:
        for k, v in weights.items():
            if k in active_weights and v >= 0:
                active_weights[k] = float(v)

    active_thresholds = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        for k, v in thresholds.items():
            if k in active_thresholds:
                active_thresholds[k] = float(v)

    hf_raw = (ai_result or {}).get("huggingface")
    gem_raw = (ai_result or {}).get("gemini")

    raw_signals = [
        _score_ai_model(hf_raw, "huggingface"),
        _score_metadata(metadata_result),
        _score_ai_model(gem_raw, "gemini"),
        _score_ela(ela_result),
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
    hf_unc = hf_raw.get("uncertainty", "High") if hf_ok else "High"

    gem_ok = bool(gem_raw and gem_raw.get("available"))
    gem_cls = gem_raw.get("classification", "") if gem_ok else ""

    meta_integ = (metadata_result or {}).get("indicators", {}).get("integrity", "")
    has_camera_hardware = bool(
        (metadata_result or {}).get("camera", {}).get("make")
        or (metadata_result or {}).get("camera", {}).get("model")
    )
    has_real_camera = has_camera_hardware and meta_integ in (
        "Consistent",
        "Modified Post-Capture",
        "Edited / Software Tagged",
    )

    supporting_evidence: list[str] = []
    conflicting_evidence: list[str] = []
    main_reasons: list[str] = []
    triggered_conditions: list[str] = []

    if not available_scores:
        trust_score = 50.0
        coverage = 0.0
        signal_std = 0.0
        assessment = VERDICT_INCONCLUSIVE
        assessment_level = "neutral"
        evidence_strength = "Weak"
        confidence = "Low"
        uncertainty = "High"
        uncertainty_level = "danger"
        show_score_percentage = False
        main_reasons.append("No automated verification checks were able to complete.")
        summary = (
            "We could not gather enough working checks to evaluate this image, "
            "so the result is inconclusive."
        )
    else:
        trust_score = round(max(0.0, min(100.0, trust_score_acc)), 1)
        coverage = available_weight_sum / total_configured_weight
        mean_s = sum(available_scores) / len(available_scores)
        variance = sum((s - mean_s) ** 2 for s in available_scores) / len(available_scores)
        signal_std = math.sqrt(variance)

        ai_conflict = (
            hf_ok
            and gem_ok
            and (
                (hf_cls == "AI-Generated" and gem_cls == "Potentially Authentic")
                or (hf_cls == "Potentially Authentic" and gem_cls == "AI-Generated")
            )
        )
        camera_vs_ai_conflict = has_real_camera and hf_cls == "AI-Generated"
        ai_metadata_flag = meta_integ == "AI Tool Tagged"

        hf_ai_prob = float(hf_raw.get("ai_probability", 0.5)) if hf_ok else 0.5
        # An AI verdict requires corroboration across independent signals:
        # either HF + Gemini agree on AI-Generated, or AI metadata + HF/Gemini agree.
        # A single uncorroborated HF prediction alone is NOT sufficient for LIKELY AI-GENERATED.
        ai_corroborated = (
            (hf_ok and hf_cls == "AI-Generated" and gem_ok and gem_cls == "AI-Generated")
            or (ai_metadata_flag and (hf_cls == "AI-Generated" or gem_cls == "AI-Generated"))
        )
        metadata_vs_visual_conflict = ai_metadata_flag and (
            has_real_camera
            or hf_cls == "Potentially Authentic"
            or gem_cls == "Potentially Authentic"
        )
        has_authentic_visual_signal = (
            (hf_ok and hf_cls == "Potentially Authentic")
            or (gem_ok and gem_cls == "Potentially Authentic")
        )

        # Determine one of the 3 final verdicts
        if (
            coverage < active_thresholds["min_coverage"]
            or ai_conflict
            or camera_vs_ai_conflict
            or metadata_vs_visual_conflict
            or signal_std > active_thresholds["max_signal_std"]
        ):
            if coverage < active_thresholds["min_coverage"]:
                triggered_conditions.append(
                    f"coverage ({coverage:.2f}) < min_coverage ({active_thresholds['min_coverage']})"
                )
            if ai_conflict:
                triggered_conditions.append(f"ai_conflict == True (HF={hf_cls}, Gemini={gem_cls})")
            if camera_vs_ai_conflict:
                triggered_conditions.append("camera_vs_ai_conflict == True (real camera EXIF vs HF AI-Generated)")
            if metadata_vs_visual_conflict:
                triggered_conditions.append("metadata_vs_visual_conflict == True (AI metadata conflicts with authentic/camera signal)")
            if signal_std > active_thresholds["max_signal_std"]:
                triggered_conditions.append(
                    f"signal_std ({signal_std:.2f}) > max_signal_std ({active_thresholds['max_signal_std']})"
                )
            assessment = VERDICT_INCONCLUSIVE
            assessment_level = "neutral"
        elif (
            ai_corroborated
            and hf_unc != "High"
            and trust_score <= active_thresholds["ai_max_score"]
        ):
            triggered_conditions.append(
                f"ai_corroborated==True (hf_ai_prob={hf_ai_prob:.2f}) & trust_score ({trust_score}) <= {active_thresholds['ai_max_score']}"
            )
            assessment = VERDICT_AI
            assessment_level = "danger"
        elif (
            trust_score >= active_thresholds["authentic_min_score"]
            and has_authentic_visual_signal
        ):
            triggered_conditions.append(
                f"trust_score ({trust_score}) >= {active_thresholds['authentic_min_score']} & has_authentic_visual_signal==True"
            )
            assessment = VERDICT_AUTHENTIC
            assessment_level = "good"
        else:
            if hf_ok and hf_cls == "AI-Generated" and not ai_corroborated:
                triggered_conditions.append(
                    f"uncorroborated_hf_ai (hf_ai_prob={hf_ai_prob:.2f}, gem_ok={gem_ok}, ai_metadata_flag={ai_metadata_flag}) -> INCONCLUSIVE"
                )
            else:
                triggered_conditions.append(
                    f"fallback_inconclusive (trust_score={trust_score}, hf_cls={hf_cls!r}, gem_cls={gem_cls!r})"
                )
            assessment = VERDICT_INCONCLUSIVE
            assessment_level = "neutral"

        # Populate Supporting vs Conflicting Evidence relative to verdict
        for sig in signals_out:
            if not sig["available"]:
                continue
            d = sig["direction"]
            msg = f"{sig['label']}: {sig['reason']}"
            if assessment == VERDICT_AUTHENTIC:
                if d == "authentic":
                    supporting_evidence.append(msg)
                elif d in ("ai", "cautious"):
                    conflicting_evidence.append(msg)
            elif assessment == VERDICT_AI:
                if d == "ai":
                    supporting_evidence.append(msg)
                elif d == "authentic":
                    conflicting_evidence.append(msg)
            else:
                if d in ("authentic", "ai"):
                    conflicting_evidence.append(msg)
                else:
                    supporting_evidence.append(msg)

        # Evidence Strength (Strong / Moderate / Weak)
        if assessment == VERDICT_INCONCLUSIVE or coverage < active_thresholds["min_coverage"]:
            evidence_strength = "Weak"
        elif (
            coverage >= active_thresholds["strong_coverage"]
            and not conflicting_evidence
            and (
                trust_score >= active_thresholds["strong_authentic_score"]
                or trust_score <= active_thresholds["strong_ai_score"]
            )
        ):
            evidence_strength = "Strong"
        else:
            evidence_strength = "Moderate"

        # Overall assessment confidence & uncertainty
        if evidence_strength == "Weak" or conflicting_evidence:
            confidence = "Low"
            uncertainty = "High"
            uncertainty_level = "danger"
        elif evidence_strength == "Moderate":
            confidence = "Moderate"
            uncertainty = "Moderate"
            uncertainty_level = "warning"
        else:
            confidence = "High"
            uncertainty = "Low"
            uncertainty_level = "good"

        show_score_percentage = (
            coverage >= active_thresholds["min_coverage"]
            and not ai_conflict
            and not camera_vs_ai_conflict
        )

        # Main reasons & plain-English summary
        if assessment == VERDICT_AUTHENTIC:
            if hf_cls == "Potentially Authentic":
                main_reasons.append("The AI image detector did not find synthetic generation patterns.")
            if has_real_camera:
                main_reasons.append("Consistent camera hardware and capture-date metadata were present.")
            if gem_cls == "Potentially Authentic":
                main_reasons.append("Supplementary visual review aligned with natural photography.")
            if not main_reasons:
                main_reasons.append("Available signals leaned toward a natural image.")
            summary = (
                "No strong signs of AI generation were found across the completed checks. "
                "This is an experimental indicator rather than guaranteed proof of authenticity."
            )
        elif assessment == VERDICT_AI:
            if ai_metadata_flag:
                main_reasons.append("File metadata explicitly names an AI image generator.")
            if hf_cls == "AI-Generated":
                main_reasons.append("The AI detection model flagged patterns associated with AI generation.")
            if gem_cls == "AI-Generated":
                main_reasons.append("Supplementary visual review noted synthetic-looking textures or details.")
            summary = (
                "Multiple indicators suggest this image may be AI-generated. "
                "However, automated detection is not infallible and cannot prove origin with certainty."
            )
        else:
            if coverage < 0.50:
                main_reasons.append("Too few detection checks were available to form a reliable conclusion.")
            if ai_conflict:
                main_reasons.append("The local AI detector and supplementary visual review disagreed.")
            if camera_vs_ai_conflict:
                main_reasons.append("Camera metadata was present, but the AI detector flagged synthetic patterns.")
            if not main_reasons:
                main_reasons.append("Signals sat in a borderline range (common with compressed or resized images).")
            summary = (
                "The available evidence is mixed, weak, or borderline, so we cannot reliably classify "
                "this image as authentic or AI-generated."
            )

    model_agreement = (
        (ai_result or {}).get("comparison", {}).get("agreement")
        or ("Single Check Only" if (hf_ok ^ gem_ok) else ("Unavailable" if not (hf_ok or gem_ok) else "Checked"))
    )

    return {
        "trust_score": trust_score,
        "score_label": "Experimental Indicator (Uncalibrated)",
        "show_score_percentage": show_score_percentage,
        "assessment": assessment,
        "assessment_level": assessment_level,
        "evidence_strength": evidence_strength,
        "confidence": confidence,
        "uncertainty": uncertainty,
        "uncertainty_level": uncertainty_level,
        "model_agreement": model_agreement,
        "coverage": round(coverage, 3),
        "signal_std": round(signal_std, 2),
        "main_reasons": main_reasons,
        "supporting_evidence": supporting_evidence,
        "conflicting_evidence": conflicting_evidence,
        "triggered_conditions": triggered_conditions,
        "summary": summary,
        "signals": signals_out,
    }
