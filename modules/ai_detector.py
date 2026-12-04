"""AI-generated image detection module combining SigLIP AI detector and Gemini Vision.

Pretrained Hugging Face Model:
    - Model ID: ``Ateeqq/ai-vs-human-image-detector``
      (``SiglipForImageClassification``, Apache-2.0 license).
    - Training Data: 120,000 balanced images (60,000 AI-generated across Midjourney,
      Stable Diffusion, and DALL-E; 60,000 real photographs).
    - Input Preprocessing: ``AutoImageProcessor`` resizing and normalizing to 224x224 RGB
      (mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)).
    - Label Mapping: ``0 -> "ai"``, ``1 -> "hum"`` (human/authentic).
    - Temperature Scaling: Logits are scaled by ``DEFAULT_LOGIT_TEMPERATURE`` (1.8,
      overridable via ``MYTHORA_LOGIT_TEMPERATURE`` or function argument) before
      softmax to reduce overconfident saturation. Note: temperature-scaled softmax
      scores are **experimental heuristic indicators**, NOT statistically calibrated
      probabilities.
    - Limitations: Performance can degrade on unseen generative architectures,
      heavy social-media recompression, screenshots, or digital art/3D renders.
    - Resource Requirements: ~370 MB initial download, ~1.2 GB RAM on CPU
      (CUDA GPU used automatically when available).
"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from io import BytesIO
import json
import math
import os
import re
from typing import Any

from PIL import Image
import streamlit as st

HF_MODEL_ID = "Ateeqq/ai-vs-human-image-detector"
GEMINI_MODEL_ID = "gemini-2.5-flash"
DEFAULT_LOGIT_TEMPERATURE = 1.8
HF_TIMEOUT_SEC = 45
GEMINI_TIMEOUT_SEC = 22

HF_MODEL_INFO: dict[str, Any] = {
    "model_id": HF_MODEL_ID,
    "architecture": "SigLIP Vision Transformer (224x224)",
    "license": "Apache-2.0",
    "resources": "~370 MB initial download, ~1.2 GB RAM (CPU) or CUDA GPU",
    "limitations": [
        "Trained on a 120k balanced dataset (Midjourney, Stable Diffusion, DALL-E vs. real photos); newer generators may behave differently.",
        "Heavy JPEG compression, screenshots, resizing, or filters can shift predicted probabilities.",
        "Digital illustrations, 3D renders, and heavily retouched photos may trigger false-positive AI scores.",
        "Temperature-scaled softmax scores are uncalibrated experimental indicators, not true probabilities.",
    ],
}

_GEMINI_FORENSIC_PROMPT = """You are an objective digital media forensics assistant.
Analyze the provided image for visual indicators of synthetic/AI generation versus real-world photography.
Inspect:
1. Anatomical, structural, or geometric consistency (hands, eyes, symmetry, perspective).
2. Lighting, reflections, and shadow coherence.
3. Surface textures (skin pores, fabric weave, hair strands, background bokeh).
4. Text rendering or fine repetitive patterns.

Return ONLY valid JSON with this exact schema:
{
  "classification": "AI-Generated" | "Potentially Authentic" | "Uncertain",
  "ai_likelihood": <float between 0.0 and 1.0>,
  "confidence": <float between 0.0 and 1.0>,
  "uncertainty": "Low" | "Moderate" | "High",
  "visual_observations": [<2 to 4 concise strings>],
  "reasoning": "<1-2 sentence objective summary noting any uncertainty>"
}
Treat your assessment as supplementary visual evidence, never definitive proof."""


def _get_logit_temperature(override: float | None = None) -> float:
    """Resolve a positive logit temperature from override or environment."""
    if override is not None and override > 0:
        return float(override)
    raw = os.getenv("MYTHORA_LOGIT_TEMPERATURE", "")
    if raw:
        try:
            val = float(raw)
            if val > 0 and math.isfinite(val):
                return val
        except ValueError:
            pass
    return DEFAULT_LOGIT_TEMPERATURE


def _get_gemini_api_key() -> str:
    """Read GEMINI_API_KEY securely from environment variables or Streamlit Secrets."""
    env_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "") or "").strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return ""


def _ensure_rgb(image: Image.Image) -> Image.Image:
    """Convert a PIL Image to RGB safely for model inference."""
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (241, 243, 230))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return image.convert("RGB")


def _compute_uncertainty(ai_prob: float) -> str:
    """Derive qualitative uncertainty from distance to the 0.50 decision boundary."""
    margin = abs(ai_prob - 0.5)
    if margin < 0.14:
        return "High"
    if margin < 0.28:
        return "Moderate"
    return "Low"


def _classify_from_probability(ai_prob: float) -> str:
    """Map temperature-scaled AI score into a three-tier classification."""
    if 0.38 <= ai_prob <= 0.62:
        return "Uncertain / Borderline"
    if ai_prob > 0.62:
        return "AI-Generated"
    return "Potentially Authentic"


@st.cache_resource(show_spinner=False)
def _load_hf_model() -> tuple[Any, Any, str]:
    """Download (once) and cache the SigLIP processor and classifier model."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_label = "GPU (CUDA)" if device == "cuda" else "CPU"

    try:
        processor = AutoImageProcessor.from_pretrained(HF_MODEL_ID, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(HF_MODEL_ID, local_files_only=True)
    except OSError:
        processor = AutoImageProcessor.from_pretrained(HF_MODEL_ID)
        model = AutoModelForImageClassification.from_pretrained(HF_MODEL_ID)

    model.to(device)
    model.eval()
    return processor, model, device_label


def _is_ai_label(label: str) -> bool:
    lower = label.strip().lower()
    return lower in ("ai", "artificial", "fake", "generated", "synthetic") or any(
        tok in lower for tok in ("artificial", "fake", "generated", "synthetic")
    )


def _is_human_label(label: str) -> bool:
    lower = label.strip().lower()
    return lower in ("hum", "human", "real", "authentic", "natural") or any(
        tok in lower for tok in ("human", "real", "authentic", "natural")
    )


def _center_square_crop(image: Image.Image) -> Image.Image:
    """Return an aspect-preserving center square crop for multi-view inference."""
    w, h = image.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def _run_hf_detector(
    image: Image.Image, temperature: float | None = None
) -> dict[str, Any]:
    """Run local SigLIP classification with multi-crop consistency and temperature scaling."""
    try:
        import torch
        import transformers  # noqa: F401
    except ImportError as exc:
        return {
            "available": False,
            "model_id": HF_MODEL_ID,
            "status": "dependency_missing",
            "error": (
                f"Required ML packages are not installed ({exc}). "
                "Install `transformers` and `torch` from requirements.txt."
            ),
        }

    active_temp = _get_logit_temperature(temperature)

    try:
        processor, model, device_label = _load_hf_model()
        rgb_image = _ensure_rgb(image)
        w, h = rgb_image.size
        views = [rgb_image]
        if min(w, h) >= 256 and abs(w - h) > 16:
            views.append(_center_square_crop(rgb_image))

        inputs = processor(images=views, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = model(**inputs).logits
            avg_logits = logits.mean(dim=0, keepdim=True)
            raw_softmax = torch.softmax(avg_logits, dim=-1)[0].cpu().tolist()
            per_view_probs = torch.softmax(logits / active_temp, dim=-1).cpu().tolist()
            scaled_probs = torch.softmax(avg_logits / active_temp, dim=-1)[0].cpu().tolist()
            raw_logits_list = [round(float(v), 4) for v in avg_logits[0].cpu().tolist()]
    except Exception as exc:
        return {
            "available": False,
            "model_id": HF_MODEL_ID,
            "status": "inference_error",
            "error": f"AI detection model could not complete: {exc}",
        }

    id2label = getattr(model.config, "id2label", {}) or {}
    ai_prob = 0.0
    authentic_prob = 0.0
    raw_scores: dict[str, float] = {}
    raw_softmax_scores: dict[str, float] = {}
    ai_indices: list[int] = []

    for idx, score in enumerate(scaled_probs):
        label = str(id2label.get(idx, id2label.get(str(idx), f"class_{idx}"))).strip()
        raw_scores[label] = round(float(score), 4)
        raw_softmax_scores[label] = round(float(raw_softmax[idx]), 4)
        if _is_ai_label(label):
            ai_prob = max(ai_prob, float(score))
            ai_indices.append(idx)
        elif _is_human_label(label):
            authentic_prob = max(authentic_prob, float(score))

    total = ai_prob + authentic_prob
    # Never silently treat unrecognized labels as a valid 50/50 result.
    if total <= 0 or not ai_indices:
        return {
            "available": False,
            "model_id": HF_MODEL_ID,
            "device": device_label,
            "status": "invalid_labels",
            "error": (
                f"Model returned unrecognized class labels ({list(raw_scores.keys())}); "
                "cannot map AI vs. authentic scores safely."
            ),
        }

    ai_prob /= total
    authentic_prob /= total

    view_spread = 0.0
    if len(per_view_probs) > 1:
        ai_idx = ai_indices[0]
        view_ai_scores = [vp[ai_idx] for vp in per_view_probs]
        view_spread = max(view_ai_scores) - min(view_ai_scores)

    classification = _classify_from_probability(ai_prob)
    confidence = max(ai_prob, authentic_prob)
    uncertainty = _compute_uncertainty(ai_prob)
    if view_spread > 0.25 and uncertainty == "Low":
        uncertainty = "Moderate"
    elif view_spread > 0.40:
        uncertainty = "High"
        classification = "Uncertain / Borderline"

    pred_idx = int(max(range(len(scaled_probs)), key=lambda i: scaled_probs[i]))
    predicted_class = str(id2label.get(pred_idx, id2label.get(str(pred_idx), f"class_{pred_idx}"))).strip()

    return {
        "available": True,
        "model_id": HF_MODEL_ID,
        "id2label": {str(k): str(v) for k, v in id2label.items()},
        "raw_logits": raw_logits_list,
        "raw_softmax_probs": raw_softmax_scores,
        "scaled_probs": raw_scores,
        "predicted_class": predicted_class,
        "device": device_label,
        "status": "ok",
        "classification": classification,
        "confidence": round(confidence, 4),
        "ai_probability": round(ai_prob, 4),
        "authentic_probability": round(authentic_prob, 4),
        "uncertainty": uncertainty,
        "view_spread": round(view_spread, 4),
        "temperature": active_temp,
        "is_calibrated": False,
        "raw_scores": raw_scores,
    }


def _parse_gemini_json(raw_text: str) -> dict[str, Any]:
    """Extract and validate JSON payload from Gemini response text."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Gemini response JSON root must be an object.")

    if "ai_likelihood" not in parsed:
        raise ValueError("Gemini response missing required 'ai_likelihood' field.")

    raw_ai = parsed["ai_likelihood"]
    if isinstance(raw_ai, bool) or not isinstance(raw_ai, (int, float)):
        raise ValueError("Gemini 'ai_likelihood' must be a numeric value.")
    ai_likelihood = float(raw_ai)
    if not math.isfinite(ai_likelihood) or not (0.0 <= ai_likelihood <= 1.0):
        raise ValueError("Gemini 'ai_likelihood' must be between 0.0 and 1.0.")

    raw_conf = parsed.get("confidence", max(ai_likelihood, 1.0 - ai_likelihood))
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        raise ValueError("Gemini 'confidence' must be a numeric value.")
    confidence = float(raw_conf)
    if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
        raise ValueError("Gemini 'confidence' must be between 0.0 and 1.0.")

    raw_cls = str(parsed.get("classification", "")).strip()
    allowed_cls = {
        "AI-Generated": "AI-Generated",
        "Potentially Authentic": "Potentially Authentic",
        "Uncertain": "Uncertain / Borderline",
        "Uncertain / Borderline": "Uncertain / Borderline",
    }
    if raw_cls and raw_cls not in allowed_cls:
        raise ValueError(f"Unexpected Gemini classification value: {raw_cls!r}")
    classification = allowed_cls.get(raw_cls) or _classify_from_probability(ai_likelihood)

    raw_unc = str(parsed.get("uncertainty", "")).strip()
    uncertainty = raw_unc if raw_unc in ("Low", "Moderate", "High") else _compute_uncertainty(ai_likelihood)

    observations = parsed.get("visual_observations") or []
    if not isinstance(observations, list):
        observations = [str(observations)]
    observations = [str(item) for item in observations[:5]]
    reasoning = str(parsed.get("reasoning") or "").strip()

    return {
        "classification": classification,
        "raw_classification": raw_cls or classification,
        "ai_likelihood": ai_likelihood,
        "confidence": confidence,
        "uncertainty": uncertainty,
        "visual_observations": observations,
        "reasoning": reasoning,
    }


def _run_gemini_vision(image: Image.Image) -> dict[str, Any]:
    """Run supplementary visual review via Gemini Vision API with strict validation."""
    api_key = _get_gemini_api_key()
    if not api_key:
        return {
            "available": False,
            "model_id": GEMINI_MODEL_ID,
            "status": "missing_api_key",
            "error": (
                "GEMINI_API_KEY is not configured in .env or Streamlit Secrets. "
                "Add a valid key to enable supplementary Gemini visual review."
            ),
        }

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        return {
            "available": False,
            "model_id": GEMINI_MODEL_ID,
            "status": "dependency_missing",
            "error": (
                f"Google GenAI SDK is not installed ({exc}). "
                "Install `google-genai` from requirements.txt."
            ),
        }

    try:
        rgb_image = _ensure_rgb(image)
        buf = BytesIO()
        try:
            rgb_image.save(buf, format="JPEG", quality=90)
            image_bytes = buf.getvalue()
        finally:
            buf.close()

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=20000),
        )
        response = client.models.generate_content(
            model=GEMINI_MODEL_ID,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                _GEMINI_FORENSIC_PROMPT,
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

        raw_text = getattr(response, "text", None) or ""
        if not raw_text.strip():
            raise ValueError("Gemini API returned an empty response.")

        validated = _parse_gemini_json(raw_text)
    except Exception as exc:
        return {
            "available": False,
            "model_id": GEMINI_MODEL_ID,
            "status": "api_error",
            "error": f"Gemini visual review unavailable: {exc}",
        }

    ai_likelihood = validated["ai_likelihood"]
    return {
        "available": True,
        "model_id": GEMINI_MODEL_ID,
        "status": "ok",
        "classification": validated["classification"],
        "raw_classification": validated["raw_classification"],
        "confidence": round(validated["confidence"], 4),
        "ai_probability": round(ai_likelihood, 4),
        "authentic_probability": round(1.0 - ai_likelihood, 4),
        "uncertainty": validated["uncertainty"],
        "visual_observations": validated["visual_observations"],
        "reasoning": validated["reasoning"],
        "is_calibrated": False,
    }


def _build_comparison(
    hf_result: dict[str, Any], gemini_result: dict[str, Any]
) -> dict[str, Any]:
    """Compare local detector and Gemini visual review and assess uncertainty."""
    hf_ok = hf_result.get("available", False)
    gem_ok = gemini_result.get("available", False)

    if not hf_ok and not gem_ok:
        return {
            "agreement": "Unavailable",
            "agreement_level": "danger",
            "combined_uncertainty": "High",
            "uncertainty_level": "danger",
            "summary": "Neither automated AI check could complete analysis.",
        }

    if hf_ok and gem_ok:
        hf_cls = hf_result["classification"]
        gem_cls = gemini_result["classification"]
        hf_unc = hf_result["uncertainty"]
        gem_unc = gemini_result["uncertainty"]

        if hf_cls == gem_cls and "Uncertain" not in hf_cls:
            agreement = "Models Agree"
            agreement_level = "good"
            combined_uncertainty = (
                "Moderate" if ("Moderate" in (hf_unc, gem_unc) or "High" in (hf_unc, gem_unc)) else "Low"
            )
            summary = f"Both checks independently leaned toward '{hf_cls}'."
        elif "Uncertain" in hf_cls or "Uncertain" in gem_cls:
            agreement = "Borderline / Mixed"
            agreement_level = "warning"
            combined_uncertainty = "High"
            summary = "At least one check returned a borderline signal; treat results with caution."
        else:
            agreement = "Models Disagree"
            agreement_level = "warning"
            combined_uncertainty = "High"
            summary = "The automated classifier and visual review disagreed, indicating high uncertainty."
    else:
        active_res = hf_result if hf_ok else gemini_result
        agreement = "Single Check Only"
        agreement_level = "neutral"
        raw_unc = active_res.get("uncertainty", "Moderate")
        combined_uncertainty = "Moderate" if raw_unc == "Low" else raw_unc
        summary = "Only one AI check was available; cross-checking was limited."

    uncertainty_level = {
        "Low": "good",
        "Moderate": "warning",
        "High": "danger",
    }.get(combined_uncertainty, "neutral")

    return {
        "agreement": agreement,
        "agreement_level": agreement_level,
        "combined_uncertainty": combined_uncertainty,
        "uncertainty_level": uncertainty_level,
        "summary": summary,
    }


def _prepare_inference_image(image: Image.Image, max_dim: int = 1024) -> Image.Image:
    """Convert to RGB and downscale oversized images for faster model inference."""
    rgb = _ensure_rgb(image)
    if max(rgb.size) > max_dim:
        resized = rgb.copy()
        resized.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        return resized
    return rgb


def detect_ai_artifacts(
    image: Image.Image, temperature: float | None = None
) -> dict[str, Any]:
    """Run SigLIP AI detection and supplementary Gemini Vision review concurrently.

    Uses non-blocking executor shutdown on timeout so a hung service cannot
    block the Streamlit request thread indefinitely. Note: Python cannot force-kill
    an already-running native C/HTTP call, so underlying socket timeouts also apply.
    """
    inference_img = _prepare_inference_image(image)
    executor = ThreadPoolExecutor(max_workers=2)
    try:
        hf_future = executor.submit(_run_hf_detector, inference_img, temperature)
        gem_future = executor.submit(_run_gemini_vision, inference_img)

        try:
            hf_result = hf_future.result(timeout=HF_TIMEOUT_SEC)
        except FuturesTimeoutError:
            hf_result = {
                "available": False,
                "model_id": HF_MODEL_ID,
                "status": "timeout",
                "error": f"AI detection model timed out after {HF_TIMEOUT_SEC}s.",
            }
        except Exception as exc:
            hf_result = {
                "available": False,
                "model_id": HF_MODEL_ID,
                "status": "inference_error",
                "error": f"AI detection failed: {exc}",
            }

        try:
            gemini_result = gem_future.result(timeout=GEMINI_TIMEOUT_SEC)
        except FuturesTimeoutError:
            gemini_result = {
                "available": False,
                "model_id": GEMINI_MODEL_ID,
                "status": "timeout",
                "error": f"Gemini visual review timed out after {GEMINI_TIMEOUT_SEC}s.",
            }
        except Exception as exc:
            gemini_result = {
                "available": False,
                "model_id": GEMINI_MODEL_ID,
                "status": "api_error",
                "error": f"Gemini visual review failed: {exc}",
            }
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    comparison = _build_comparison(hf_result, gemini_result)

    return {
        "huggingface": hf_result,
        "gemini": gemini_result,
        "comparison": comparison,
        "model_info": HF_MODEL_INFO,
    }
