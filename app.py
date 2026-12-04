"""Mythora – AI Image Authenticity Checker (Main Streamlit Application)."""

from io import BytesIO
from math import gcd
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import streamlit.components.v1 as components

from modules.ai_detector import _get_gemini_api_key, detect_ai_artifacts
from modules.ela import run_ela
from modules.metadata import extract_metadata
from modules.report import generate_reference_id, generate_report
from modules.scoring import compute_authenticity_score
from modules.ui import (
    inject_custom_cursor,
    load_custom_css,
    render_ai_generation_card,
    render_diagnostic_panel,
    render_file_info_card,
    render_footer,
    render_image_editing_card,
    render_image_information_card,
    render_landing_hero,
    render_overall_result_section,
    render_privacy_notice,
    render_report_download_section,
    render_sidebar,
    render_topbar,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SUPPORTED_FORMATS = ["jpg", "jpeg", "png", "webp"]

load_dotenv(BASE_DIR / ".env")


def _get_max_file_size_mb() -> int:
    """Parse max upload size from environment or Streamlit Secrets with safe fallback."""
    raw_value = os.getenv("MYTHORA_MAX_FILE_SIZE_MB", "")
    if not raw_value:
        try:
            raw_value = str(st.secrets.get("MYTHORA_MAX_FILE_SIZE_MB", "") or "")
        except Exception:
            raw_value = ""
    if not raw_value:
        raw_value = "20"
    try:
        parsed = int(raw_value)
        return parsed if parsed > 0 else 20
    except ValueError:
        return 20


def _format_file_size(num_bytes: int) -> str:
    """Format byte count into human-readable units."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _compute_aspect_ratio(width: int, height: int) -> str:
    """Compute simplified integer aspect ratio."""
    if width <= 0 or height <= 0:
        return "—"
    divisor = gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def _load_and_validate_image(
    uploaded_file: Any, max_size_mb: int
) -> tuple[Image.Image, Image.Image, dict[str, str]]:
    """Validate uploaded image bytes, open with Pillow, and extract telemetry."""
    raw_bytes = uploaded_file.getvalue()
    file_size_bytes = len(raw_bytes)

    if file_size_bytes == 0:
        raise ValueError("The uploaded file is empty.")

    max_bytes = max_size_mb * 1024 * 1024
    if file_size_bytes > max_bytes:
        raise ValueError(
            f"File size ({_format_file_size(file_size_bytes)}) exceeds the "
            f"{max_size_mb} MB limit."
        )

    with Image.open(BytesIO(raw_bytes)) as probe:
        detected_format = probe.format or "Unknown"
        probe.verify()

    raw_image = Image.open(BytesIO(raw_bytes))
    display_image = ImageOps.exif_transpose(raw_image)

    width, height = display_image.size
    file_info = {
        "filename": uploaded_file.name,
        "format": detected_format.upper(),
        "dimensions": f"{width} × {height} px",
        "file_size": _format_file_size(file_size_bytes),
        "color_mode": display_image.mode or "Unknown",
        "aspect_ratio": _compute_aspect_ratio(width, height),
    }
    return display_image, raw_image, file_info


def _clear_analysis_state(reset_uploader: bool = False) -> None:
    """Clear cached analysis results and optionally reset the file uploader."""
    for key in (
        "analysis_triggered_for",
        "analysis_in_progress",
        "metadata_cache",
        "ela_cache",
        "ai_cache",
        "pdf_cache",
        "report_ref_id",
        "stage_errors",
    ):
        st.session_state.pop(key, None)
    if reset_uploader:
        st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1


def _remove_custom_cursor() -> None:
    """Remove the custom cursor element when disabled in Settings."""
    components.html(
        """
        <script>
        (function() {
            try {
                const el = window.parent.document.getElementById('mythora-cursor-root');
                if (el) el.remove();
            } catch (_) {}
        })();
        </script>
        """,
        height=0,
    )


def _apply_motion_preferences() -> None:
    """Apply user animation and reduced-motion preferences via CSS."""
    anim_on = st.session_state.get("pref_animations", True)
    reduced_motion = st.session_state.get("pref_reduced_motion", False)
    if not anim_on or reduced_motion:
        st.markdown(
            """
            <style>
            *, *::before, *::after {
                animation: none !important;
                transition: none !important;
            }
            .hero-orb-1, .hero-orb-2 {
                display: none !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )


@st.dialog("Settings")
def _render_settings_dialog(max_file_size_mb: int) -> None:
    """Render the functional Settings modal."""
    st.markdown("#### Appearance")
    st.caption("Theme: **Pistachio × Burnt Orange**")
    st.markdown(
        """
        <div class="swatch-row">
            <span class="swatch-chip"><span class="swatch-dot" style="background:#F1F3E6;"></span>#F1F3E6</span>
            <span class="swatch-chip"><span class="swatch-dot" style="background:#E5EBD7;"></span>#E5EBD7</span>
            <span class="swatch-chip"><span class="swatch-dot" style="background:#C9D9A9;"></span>#C9D9A9</span>
            <span class="swatch-chip"><span class="swatch-dot" style="background:#42563A;"></span>#42563A</span>
            <span class="swatch-chip"><span class="swatch-dot" style="background:#E8793E;"></span>#E8793E</span>
            <span class="swatch-chip"><span class="swatch-dot" style="background:#FFFDF7;"></span>#FFFDF7</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Animations & Accessibility")
    st.toggle(
        "Enable decorative animations",
        key="pref_animations",
        help="Controls floating hero accents, card transitions, and shimmer effects.",
    )
    st.toggle(
        "Enable custom animated cursor (desktop)",
        key="pref_cursor",
        help="Shows a trailing ring cursor on desktop devices.",
    )
    st.toggle(
        "Reduced motion mode",
        key="pref_reduced_motion",
        help="Disables decorative motion and custom cursor effects.",
    )
    st.toggle(
        "Developer diagnostic panel",
        key="pref_debug_panel",
        help="Show raw detector logits, metadata flags, ELA metrics, and scoring triggers.",
    )

    st.markdown("---")
    st.markdown("#### Upload & Privacy Information")
    formats_str = ", ".join(fmt.upper() for fmt in SUPPORTED_FORMATS)
    st.markdown(f"- **Supported formats:** {formats_str}")
    st.markdown(f"- **Maximum file size:** {max_file_size_mb} MB")
    st.markdown(
        "- **Privacy:** Uploaded images are processed in memory for your active session "
        "and are not permanently stored on disk."
    )

    st.markdown("#### AI Review Information")
    gemini_configured = bool(_get_gemini_api_key())
    if gemini_configured:
        st.success(
            "Optional external AI visual review is enabled. When you run an analysis, "
            "a compressed copy of the image is sent securely for supplementary visual review."
        )
    else:
        st.info(
            "Optional external AI visual review is not configured. Local image detection, "
            "editing analysis, and image information checks still run normally."
        )


def main() -> None:
    """Configure and render the Mythora Streamlit application."""
    app_name = os.getenv(
        "MYTHORA_APP_NAME", "Mythora – AI Image Authenticity Checker"
    )
    max_file_size_mb = _get_max_file_size_mb()

    st.set_page_config(
        page_title=app_name,
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "pref_animations" not in st.session_state:
        st.session_state["pref_animations"] = True
    if "pref_cursor" not in st.session_state:
        st.session_state["pref_cursor"] = True
    if "pref_reduced_motion" not in st.session_state:
        st.session_state["pref_reduced_motion"] = False
    if "pref_debug_panel" not in st.session_state:
        st.session_state["pref_debug_panel"] = os.getenv("MYTHORA_DEBUG", "false").lower() == "true"

    load_custom_css(ASSETS_DIR / "styles.css")
    _apply_motion_preferences()

    if st.session_state["pref_cursor"] and not st.session_state["pref_reduced_motion"]:
        inject_custom_cursor()
    else:
        _remove_custom_cursor()

    nav_col1, nav_col2 = st.columns([5.2, 1.0], gap="small")
    with nav_col1:
        render_topbar(app_name="TruthLens · Mythora", logo_path=ASSETS_DIR / "logo.svg")
    with nav_col2:
        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        if st.button("⚙️ Settings", type="secondary", use_container_width=True, key="topbar_settings_btn"):
            _render_settings_dialog(max_file_size_mb)

    if "uploader_nonce" not in st.session_state:
        st.session_state["uploader_nonce"] = 0

    has_results = bool(st.session_state.get("analysis_triggered_for"))
    render_sidebar(
        max_file_size_mb=max_file_size_mb,
        supported_formats=SUPPORTED_FORMATS,
        has_results=has_results,
    )
    with st.sidebar:
        st.markdown("---")
        if st.button("⚙️ Settings", type="secondary", use_container_width=True, key="sidebar_settings_btn"):
            _render_settings_dialog(max_file_size_mb)

    # Landing Hero (always shown cleanly at top when no image is active)
    if not has_results:
        render_landing_hero()

    st.markdown('<div id="upload-section"></div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        label="Drop an image here or browse files",
        type=SUPPORTED_FORMATS,
        accept_multiple_files=False,
        key=f"image_uploader_{st.session_state['uploader_nonce']}",
        help=f"Supported formats: {', '.join(f.upper() for f in SUPPORTED_FORMATS)} (max {max_file_size_mb} MB)",
    )
    render_privacy_notice(max_file_size_mb=max_file_size_mb, supported_formats=SUPPORTED_FORMATS)

    if uploaded_file is None:
        _clear_analysis_state(reset_uploader=False)
        render_footer()
        return

    try:
        display_image, raw_image, file_info = _load_and_validate_image(
            uploaded_file, max_file_size_mb
        )
    except UnidentifiedImageError:
        st.error(
            "We couldn't open this file as a valid image. "
            "Please upload a non-corrupted JPG, JPEG, PNG, or WebP image."
        )
        render_footer()
        return
    except ValueError as exc:
        st.error(str(exc))
        render_footer()
        return
    except OSError as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        render_footer()
        return
    except Exception as exc:
        st.error(f"Unexpected error while reading the image: {exc}")
        render_footer()
        return

    file_token = f"{uploaded_file.name}:{uploaded_file.size}"

    # If user uploaded a different image, clear prior results cleanly
    if (
        st.session_state.get("analysis_triggered_for")
        and st.session_state.get("analysis_triggered_for") != file_token
    ):
        _clear_analysis_state(reset_uploader=False)

    preview_col, action_col = st.columns([1.15, 1.0], gap="large")
    with preview_col:
        st.markdown(
            """
            <div class="mythora-card" style="padding-bottom:0.65rem;">
                <div class="mythora-card-header" style="margin-bottom:0.25rem;">
                    <h3 class="mythora-card-title">Image Preview</h3>
                    <span class="mythora-card-tag">Session Asset</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.image(display_image, caption=file_info["filename"], use_container_width=True)

    with action_col:
        render_file_info_card(file_info)

        btn_col1, btn_col2 = st.columns([1.4, 1.0], gap="small")
        with btn_col1:
            is_busy = bool(st.session_state.get("analysis_in_progress", False))
            analyse_clicked = st.button(
                "Analyse Image",
                type="primary",
                use_container_width=True,
                disabled=is_busy,
            )
        with btn_col2:
            if st.button("Remove / Replace", type="secondary", use_container_width=True):
                _clear_analysis_state(reset_uploader=True)
                st.rerun()

        if analyse_clicked and not is_busy:
            st.session_state["analysis_triggered_for"] = file_token
            st.session_state["report_ref_id"] = generate_reference_id()
            for key in ("metadata_cache", "ela_cache", "ai_cache", "pdf_cache", "stage_errors"):
                st.session_state.pop(key, None)

    if st.session_state.get("analysis_triggered_for") == file_token:
        cache = st.session_state.get("metadata_cache", {})
        ela_cache = st.session_state.get("ela_cache", {})
        ai_cache = st.session_state.get("ai_cache", {})
        stage_errors: dict[str, str] = st.session_state.get("stage_errors", {})

        needs_initial_run = (
            (cache.get("token") != file_token and "metadata" not in stage_errors)
            or (
                ("data" not in ela_cache or ela_cache.get("key", (None,))[0] != file_token)
                and "ela" not in stage_errors
            )
            or (ai_cache.get("token") != file_token and "ai" not in stage_errors)
        )

        if needs_initial_run:
            st.session_state["analysis_in_progress"] = True
            progress_bar = st.progress(0, text="Starting image authenticity analysis...")
            try:
                with st.status("Analysing your image...", expanded=True) as status:
                    # Stage 1: Image Information
                    if cache.get("token") != file_token and "metadata" not in stage_errors:
                        progress_bar.progress(20, text="Stage 1/3: Reading image information...")
                        st.write("Reading camera, date, and location information...")
                        try:
                            cache = {"token": file_token, "data": extract_metadata(raw_image)}
                            st.session_state["metadata_cache"] = cache
                        except Exception as exc:
                            cache = {}
                            stage_errors["metadata"] = str(exc)

                    # Stage 2: Image Editing Analysis
                    if (
                        "data" not in ela_cache
                        or ela_cache.get("key", (None,))[0] != file_token
                    ) and "ela" not in stage_errors:
                        progress_bar.progress(50, text="Stage 2/3: Checking for digital editing...")
                        st.write("Running compression & editing analysis...")
                        try:
                            ela_cache = {
                                "key": (file_token, 90, 15, True),
                                "data": run_ela(
                                    display_image, quality=90, scale=15, highlight_regions=True
                                ),
                            }
                            st.session_state["ela_cache"] = ela_cache
                        except Exception as exc:
                            ela_cache = {}
                            stage_errors["ela"] = str(exc)

                    # Stage 3: AI Generation & Visual Review
                    if ai_cache.get("token") != file_token and "ai" not in stage_errors:
                        progress_bar.progress(80, text="Stage 3/3: Running AI generation checks...")
                        st.write("Running AI detection and visual review...")
                        try:
                            ai_cache = {
                                "token": file_token,
                                "data": detect_ai_artifacts(display_image),
                            }
                            st.session_state["ai_cache"] = ai_cache
                        except Exception as exc:
                            ai_cache = {}
                            stage_errors["ai"] = str(exc)

                    st.session_state["stage_errors"] = stage_errors
                    progress_bar.progress(100, text="Analysis complete")
                    status.update(
                        label="Analysis complete" if not stage_errors else "Analysis finished with warnings",
                        state="complete" if not stage_errors else "error",
                        expanded=False,
                    )
            finally:
                st.session_state["analysis_in_progress"] = False
                progress_bar.empty()

        # Display clear error messages & retry option if any stage failed
        if stage_errors:
            for stage_name, err_msg in stage_errors.items():
                st.error(f"Stage '{stage_name}' encountered an error: {err_msg}")
            if st.button("Retry Failed Checks", type="secondary"):
                st.session_state.pop("stage_errors", None)
                st.rerun()

        active_weights = {
            "huggingface": float(st.session_state.get("w_hf", 0.50)),
            "metadata": float(st.session_state.get("w_meta", 0.20)),
            "gemini": float(st.session_state.get("w_gem", 0.20)),
            "ela": float(st.session_state.get("w_ela", 0.10)),
        }

        scoring_result = compute_authenticity_score(
            metadata_result=cache.get("data"),
            ela_result=ela_cache.get("data"),
            ai_result=ai_cache.get("data"),
            weights=active_weights,
        )

        weights = render_overall_result_section(scoring_result)

        render_ai_generation_card(ai_cache.get("data"))

        active_ela = render_image_editing_card(
            ela_result=ela_cache.get("data"),
            metadata=cache.get("data"),
            display_image=display_image,
            run_ela_fn=run_ela,
            file_token=file_token,
        )

        render_image_information_card(cache.get("data"))

        if st.session_state.get("pref_debug_panel", False):
            render_diagnostic_panel(
                metadata=cache.get("data"),
                ela=active_ela,
                ai_detector=ai_cache.get("data"),
                scoring_result=scoring_result,
            )

        ref_id = st.session_state.get("report_ref_id")
        if not ref_id:
            ref_id = generate_reference_id()
            st.session_state["report_ref_id"] = ref_id

        ela_key = st.session_state.get("ela_cache", {}).get("key", (file_token, 90, 15, True))
        pdf_key = (ref_id, file_token, ela_key, tuple(sorted(weights.items())))
        pdf_cache = st.session_state.get("pdf_cache", {})
        pdf_bytes: bytes | None = None
        report_error: str | None = None

        if pdf_cache.get("key") == pdf_key:
            pdf_bytes = pdf_cache.get("bytes")
            report_error = pdf_cache.get("error")
        else:
            try:
                pdf_bytes = generate_report(
                    {
                        "reference_id": ref_id,
                        "file_info": file_info,
                        "metadata": cache.get("data"),
                        "ela": active_ela,
                        "ai_detector": ai_cache.get("data"),
                        "scoring": scoring_result,
                    }
                )
            except Exception as exc:
                report_error = str(exc)
            st.session_state["pdf_cache"] = {
                "key": pdf_key,
                "bytes": pdf_bytes,
                "error": report_error,
            }

        reset_clicked = render_report_download_section(
            pdf_bytes=pdf_bytes,
            reference_id=ref_id,
            source_filename=file_info["filename"],
            error_msg=report_error,
        )
        if reset_clicked:
            _clear_analysis_state(reset_uploader=True)
            st.rerun()

    render_footer()


if __name__ == "__main__":
    main()
