"""Comprehensive unit test suite for Mythora detection, scoring, and upload validation."""

from io import BytesIO
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image, UnidentifiedImageError
import torch

from app import _load_and_validate_image
from modules.ai_detector import _parse_gemini_json, _run_gemini_vision, _run_hf_detector
from modules.ela import run_ela
from modules.metadata import extract_metadata
from modules.scoring import (
    VERDICT_AI,
    VERDICT_AUTHENTIC,
    VERDICT_INCONCLUSIVE,
    compute_authenticity_score,
)


class _DummyUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class TestMythoraSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_img = Image.new("RGB", (320, 240), (100, 120, 90))

    def test_scoring_likely_authentic(self) -> None:
        meta = {
            "camera": {"make": "Canon", "model": "EOS R6", "display": "Canon EOS R6"},
            "indicators": {"integrity": "Consistent", "availability_score": 3},
        }
        ela = {"explanation": {"pattern_label": "Uniform Compression"}, "metrics": {"elevated_tile_count": 0}}
        ai = {
            "huggingface": {
                "available": True,
                "classification": "Potentially Authentic",
                "ai_probability": 0.12,
                "authentic_probability": 0.88,
                "uncertainty": "Low",
            },
            "gemini": {
                "available": True,
                "classification": "Potentially Authentic",
                "ai_probability": 0.15,
                "authentic_probability": 0.85,
                "uncertainty": "Low",
            },
            "comparison": {"agreement": "Models Agree"},
        }
        res = compute_authenticity_score(meta, ela, ai)
        self.assertEqual(res["assessment"], VERDICT_AUTHENTIC)
        self.assertEqual(res["evidence_strength"], "Strong")
        self.assertTrue(res["show_score_percentage"])

    def test_scoring_likely_ai(self) -> None:
        meta = {"camera": {}, "indicators": {"integrity": "Stripped / Missing", "availability_score": 0}}
        ela = {"explanation": {"pattern_label": "Uniform Compression"}, "metrics": {"elevated_tile_count": 0}}
        ai = {
            "huggingface": {
                "available": True,
                "classification": "AI-Generated",
                "ai_probability": 0.91,
                "authentic_probability": 0.09,
                "uncertainty": "Low",
            },
            "gemini": {
                "available": True,
                "classification": "AI-Generated",
                "ai_probability": 0.85,
                "authentic_probability": 0.15,
                "uncertainty": "Low",
            },
            "comparison": {"agreement": "Models Agree"},
        }
        res = compute_authenticity_score(meta, ela, ai)
        self.assertEqual(res["assessment"], VERDICT_AI)
        self.assertTrue(res["show_score_percentage"])

    def test_unavailable_hf_and_gemini(self) -> None:
        res = compute_authenticity_score(
            metadata_result=None,
            ela_result=None,
            ai_result={"huggingface": {"available": False}, "gemini": {"available": False}},
        )
        self.assertEqual(res["assessment"], VERDICT_INCONCLUSIVE)
        self.assertFalse(res["show_score_percentage"])
        self.assertEqual(res["coverage"], 0.0)

    def test_missing_exif_is_neutral(self) -> None:
        meta = extract_metadata(self.sample_img)
        self.assertFalse(meta["has_exif"])
        self.assertEqual(meta["indicators"]["integrity"], "Stripped / Missing")
        res = compute_authenticity_score(metadata_result=meta, ela_result=None, ai_result=None)
        meta_sig = next(s for s in res["signals"] if s["key"] == "metadata")
        self.assertEqual(meta_sig["score"], 50.0)
        self.assertEqual(res["assessment"], VERDICT_INCONCLUSIVE)

    def test_camera_metadata_alone_not_authentic(self) -> None:
        meta = {
            "camera": {"make": "Nikon", "model": "Z6", "display": "Nikon Z6"},
            "indicators": {"integrity": "Consistent", "availability_score": 3},
        }
        ela = run_ela(self.sample_img)
        res = compute_authenticity_score(
            metadata_result=meta,
            ela_result=ela,
            ai_result={"huggingface": {"available": False}, "gemini": {"available": False}},
        )
        self.assertEqual(res["assessment"], VERDICT_INCONCLUSIVE)

    def test_ai_tool_metadata_alone_not_unconditional_ai(self) -> None:
        meta = {
            "camera": {},
            "indicators": {"integrity": "AI Tool Tagged", "availability_score": 1},
        }
        # Metadata alone without visual corroboration should not blindly force AI verdict
        res = compute_authenticity_score(metadata_result=meta, ela_result=None, ai_result=None)
        self.assertEqual(res["assessment"], VERDICT_INCONCLUSIVE)

    def test_uncorroborated_hf_ai_prediction_is_inconclusive(self) -> None:
        ai = {
            "huggingface": {
                "available": True,
                "classification": "AI-Generated",
                "ai_probability": 0.94,
                "authentic_probability": 0.06,
                "uncertainty": "Low",
            },
            "gemini": {"available": False, "status": "missing_api_key"},
        }
        res = compute_authenticity_score(metadata_result=None, ela_result=None, ai_result=ai)
        self.assertEqual(res["assessment"], VERDICT_INCONCLUSIVE)

    def test_caption_words_do_not_trigger_ai_metadata(self) -> None:
        img = Image.new("RGB", (128, 128), (20, 40, 20))
        img.info["Description"] = "A photograph of fireflies near Leonardo da Vinci museum"
        img.info["Comment"] = "Influx of tourists"
        meta = extract_metadata(img)
        self.assertFalse(meta["software"]["has_ai_signature"])
        self.assertNotEqual(meta["indicators"]["integrity"], "AI Tool Tagged")

    def test_conflicting_detector_results_produce_inconclusive(self) -> None:
        ai = {
            "huggingface": {
                "available": True,
                "classification": "AI-Generated",
                "ai_probability": 0.90,
                "authentic_probability": 0.10,
                "uncertainty": "Low",
            },
            "gemini": {
                "available": True,
                "classification": "Potentially Authentic",
                "ai_probability": 0.10,
                "authentic_probability": 0.90,
                "uncertainty": "Low",
            },
            "comparison": {"agreement": "Models Disagree"},
        }
        res = compute_authenticity_score(metadata_result=None, ela_result=None, ai_result=ai)
        self.assertEqual(res["assessment"], VERDICT_INCONCLUSIVE)
        self.assertFalse(res["show_score_percentage"])

    def test_borderline_probabilities_produce_inconclusive(self) -> None:
        ai = {
            "huggingface": {
                "available": True,
                "classification": "Uncertain / Borderline",
                "ai_probability": 0.50,
                "authentic_probability": 0.50,
                "uncertainty": "High",
            },
            "gemini": {"available": False},
        }
        res = compute_authenticity_score(metadata_result=None, ela_result=None, ai_result=ai)
        self.assertEqual(res["assessment"], VERDICT_INCONCLUSIVE)

    def test_invalid_model_labels_not_treated_as_50_50(self) -> None:
        fake_processor = MagicMock(return_value={"pixel_values": torch.zeros((1, 3, 224, 224))})
        fake_model = MagicMock()
        fake_model.parameters.return_value = iter([torch.zeros(1)])
        fake_model.config = SimpleNamespace(id2label={0: "cat", 1: "dog"})
        fake_model.return_value = SimpleNamespace(logits=torch.tensor([[2.0, -1.0]]))

        with patch("modules.ai_detector._load_hf_model", return_value=(fake_processor, fake_model, "CPU")):
            out = _run_hf_detector(self.sample_img)

        self.assertFalse(out["available"])
        self.assertEqual(out["status"], "invalid_labels")

    def test_malformed_gemini_responses(self) -> None:
        for bad in (
            "not json at all",
            '{"classification": "AI-Generated"}',
            '{"ai_likelihood": true}',
            '{"ai_likelihood": 1.5}',
            '{"ai_likelihood": 0.7, "classification": "MAYBE_FAKE"}',
        ):
            with self.assertRaises(Exception):
                _parse_gemini_json(bad)

    def test_upload_size_validation(self) -> None:
        empty_up = _DummyUpload("empty.jpg", b"")
        with self.assertRaises(ValueError):
            _load_and_validate_image(empty_up, max_size_mb=20)

        oversized_up = _DummyUpload("big.jpg", b"x" * (2 * 1024 * 1024))
        with self.assertRaises(ValueError):
            _load_and_validate_image(oversized_up, max_size_mb=1)

    def test_missing_dependencies_handled_gracefully(self) -> None:
        with patch.dict(sys.modules, {"torch": None}):
            hf_out = _run_hf_detector(self.sample_img)
        self.assertFalse(hf_out["available"])
        self.assertEqual(hf_out["status"], "dependency_missing")

        with patch("modules.ai_detector._get_gemini_api_key", return_value="dummy-key"):
            with patch.dict(sys.modules, {"google.genai": None}):
                gem_out = _run_gemini_vision(self.sample_img)
        self.assertFalse(gem_out["available"])
        self.assertIn(gem_out["status"], ("dependency_missing", "api_error"))

    def test_corrupted_image_raises_unidentified_error(self) -> None:
        bad_up = _DummyUpload("corrupt.jpg", b"not-a-valid-image-payload")
        with self.assertRaises(UnidentifiedImageError):
            _load_and_validate_image(bad_up, max_size_mb=20)


if __name__ == "__main__":
    unittest.main()
