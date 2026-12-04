"""Premium Pistachio x Burnt Orange UI components for Mythora."""

import html
from pathlib import Path
from typing import Any, Iterable

import streamlit as st
import streamlit.components.v1 as components

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional runtime fallback
    pd = None  # type: ignore[assignment]


def inject_custom_cursor() -> None:
    """Inject a smooth desktop-only custom cursor with burnt-orange hover highlights."""
    components.html(
        """
        <script>
        (function() {
            try {
                const win = window.parent;
                const doc = win.document;
                if (!doc || !doc.body) return;
                if (win.innerWidth < 768) return;
                if (win.matchMedia && win.matchMedia('(pointer: coarse)').matches) return;
                if (win.matchMedia && win.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

                if (doc.getElementById('mythora-cursor-root')) return;

                const root = doc.createElement('div');
                root.id = 'mythora-cursor-root';
                root.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:999999;overflow:hidden;';

                const ring = doc.createElement('div');
                ring.style.cssText = [
                    'position:fixed',
                    'top:0',
                    'left:0',
                    'width:30px',
                    'height:30px',
                    'border-radius:50%',
                    'border:1.5px solid rgba(66,86,58,0.65)',
                    'transform:translate3d(-100px,-100px,0)',
                    'transition:width 0.18s ease,height 0.18s ease,border-color 0.18s ease,background 0.18s ease',
                    'pointer-events:none',
                    'will-change:transform'
                ].join(';');

                const dot = doc.createElement('div');
                dot.style.cssText = [
                    'position:fixed',
                    'top:0',
                    'left:0',
                    'width:6px',
                    'height:6px',
                    'border-radius:50%',
                    'background:#42563A',
                    'transform:translate3d(-100px,-100px,0)',
                    'transition:background 0.18s ease,transform 0.04s linear',
                    'pointer-events:none',
                    'will-change:transform'
                ].join(';');

                root.appendChild(ring);
                root.appendChild(dot);
                doc.body.appendChild(root);

                let mx = -100, my = -100, rx = -100, ry = -100;
                let hovered = false;

                doc.addEventListener('mousemove', function(e) {
                    mx = e.clientX;
                    my = e.clientY;
                    dot.style.transform = `translate3d(${mx - 3}px, ${my - 3}px, 0)`;

                    const target = e.target && e.target.closest
                        ? e.target.closest('button, a, [role="button"], summary, .mythora-card, input[type="range"]')
                        : null;
                    if (target && !hovered) {
                        hovered = true;
                        ring.style.width = '40px';
                        ring.style.height = '40px';
                        ring.style.borderColor = '#E8793E';
                        ring.style.background = 'rgba(232,121,62,0.10)';
                        dot.style.background = '#E8793E';
                    } else if (!target && hovered) {
                        hovered = false;
                        ring.style.width = '30px';
                        ring.style.height = '30px';
                        ring.style.borderColor = 'rgba(66,86,58,0.65)';
                        ring.style.background = 'transparent';
                        dot.style.background = '#42563A';
                    }
                }, { passive: true });

                function tick() {
                    rx += (mx - rx) * 0.2;
                    ry += (my - ry) * 0.2;
                    const offset = hovered ? 20 : 15;
                    ring.style.transform = `translate3d(${rx - offset}px, ${ry - offset}px, 0)`;
                    win.requestAnimationFrame(tick);
                }
                win.requestAnimationFrame(tick);
            } catch (_) {
                // Preserve default cursor silently if initialization fails
            }
        })();
        </script>
        """,
        height=0,
    )


def load_custom_css(css_path: Path) -> None:
    """Inject custom CSS from an external stylesheet into the Streamlit app."""
    if not css_path.exists():
        return
    try:
        css_content = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
    except OSError:
        pass


def _read_svg_markup(logo_path: Path) -> str:
    """Return inline SVG markup if available, otherwise a fallback monogram."""
    if logo_path.exists():
        try:
            return logo_path.read_text(encoding="utf-8")
        except OSError:
            pass
    return (
        '<div style="width:36px;height:36px;border-radius:10px;background:#42563A;'
        'display:flex;align-items:center;justify-content:center;font-weight:800;'
        'font-size:1.1rem;color:#F1F3E6;">M</div>'
    )


def render_topbar(app_name: str, logo_path: Path) -> None:
    """Render the clean top brand strip."""
    logo_svg = _read_svg_markup(logo_path)
    st.markdown(
        f"""
        <div class="mythora-topbar">
            <div class="mythora-brand">
                <div class="mythora-logo-wrap">{logo_svg}</div>
                <span class="mythora-brand-name">{html.escape(app_name)}</span>
            </div>
            <span class="mythora-pill">
                <span class="mythora-dot"></span>
                Image Authenticity Studio
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing_hero() -> None:
    """Render the redesigned hero section with CTAs and How It Works toggle."""
    st.markdown(
        """
        <div class="hero-shell">
            <div class="hero-orb-1"></div>
            <div class="hero-orb-2"></div>
            <div class="hero-eyebrow">AI &amp; Photo Forensics</div>
            <h1 class="hero-headline">See Beyond the <span>Image.</span></h1>
            <p class="hero-subtitle">
                Discover whether an image shows signs of AI generation or digital manipulation
                with intelligent image analysis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.15, 1.0, 2.2], gap="medium")
    with cta1:
        st.markdown(
            '<a href="#upload-section" style="text-decoration:none;display:block;">'
            '<div style="background:#E8793E;color:#FFFFFF;text-align:center;padding:0.68rem 1.1rem;'
            'border-radius:12px;font-weight:700;font-size:0.92rem;border:1px solid #C65D2E;'
            'box-shadow:0 8px 20px -8px rgba(232,121,62,0.55);">Analyse an Image</div></a>',
            unsafe_allow_html=True,
        )
    with cta2:
        if st.button("How It Works", type="secondary", use_container_width=True):
            st.session_state["show_how_it_works"] = not st.session_state.get(
                "show_how_it_works", False
            )

    if st.session_state.get("show_how_it_works", False):
        c1, c2, c3 = st.columns(3, gap="medium")
        steps = [
            ("1. Upload", "Drop a JPG, PNG, or WebP image. It stays in memory for your session."),
            ("2. Multi-Check Analysis", "Mythora inspects AI patterns, compression consistency, and file details."),
            ("3. Clear Assessment", "Receive a plain-English verdict, expandable evidence, and a PDF report."),
        ]
        for col, (title, desc) in zip((c1, c2, c3), steps):
            with col:
                st.markdown(
                    f"""
                    <div class="mythora-card" style="margin-top:0.5rem;">
                        <div class="mythora-card-title" style="color:#42563A;margin-bottom:0.3rem;">
                            {html.escape(title)}
                        </div>
                        <p style="color:#73796B;font-size:0.84rem;margin:0;line-height:1.5;">
                            {html.escape(desc)}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_sidebar(
    max_file_size_mb: int,
    supported_formats: Iterable[str],
    has_results: bool = False,
) -> None:
    """Render a clean, distraction-free sidebar."""
    formats_label = ", ".join(fmt.upper() for fmt in supported_formats)

    with st.sidebar:
        st.markdown("### Analysis Checks")
        for label in (
            "AI Generation Analysis",
            "Image Editing Analysis",
            "Image Information",
            "Verification Report",
        ):
            st.markdown(
                f"""
                <div class="module-row">
                    <div class="module-name">{html.escape(label)}</div>
                    <span class="module-status">Ready</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if has_results:
            st.markdown("---")
            st.markdown("### Results Navigation")
            nav_links = [
                ("Overall Assessment", "#overall-result"),
                ("AI Generation Analysis", "#ai-generation"),
                ("Image Editing Analysis", "#image-editing"),
                ("Image Information", "#image-information"),
                ("Export Report", "#export-report"),
            ]
            st.markdown(
                "".join(
                    f'<a class="sidebar-nav-link" href="{href}"><span>{label}</span><span>&rarr;</span></a>'
                    for label, href in nav_links
                ),
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### File Limits")
        st.markdown(
            f"""
            <div class="mythora-card" style="padding:0.85rem 1rem;">
                <div class="info-label">Supported Formats</div>
                <div class="info-value" style="font-size:0.84rem;margin-bottom:0.55rem;">
                    {html.escape(formats_label)}
                </div>
                <div class="info-label">Maximum Size</div>
                <div class="info-value" style="font-size:0.84rem;">
                    {max_file_size_mb} MB
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_privacy_notice(max_file_size_mb: int, supported_formats: Iterable[str]) -> None:
    """Render supported file formats and a clear privacy statement."""
    formats_label = ", ".join(fmt.upper() for fmt in supported_formats)
    st.markdown(
        f"""
        <div class="privacy-strip">
            <span style="font-size:1.05rem;">&#128274;</span>
            <div>
                <strong>Privacy &amp; File Handling:</strong> Images ({html.escape(formats_label)}, up to {max_file_size_mb} MB)
                are processed in memory for your active session and are not permanently stored.
                If optional AI visual review is enabled, a compressed copy is sent securely to the configured API.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_file_info_card(file_info: dict[str, str]) -> None:
    """Render uploaded image properties before analysis."""
    items = [
        ("Filename", file_info.get("filename", "—")),
        ("Dimensions", file_info.get("dimensions", "—")),
        ("File Size", file_info.get("file_size", "—")),
        ("Format", file_info.get("format", "—")),
    ]
    grid_items = "".join(
        f"""
        <div class="info-item">
            <div class="info-label">{html.escape(label)}</div>
            <div class="info-value">{html.escape(value)}</div>
        </div>
        """
        for label, value in items
    )

    st.markdown(
        f"""
        <div class="mythora-card">
            <div class="mythora-card-header">
                <h3 class="mythora-card-title">Selected Image</h3>
                <span class="mythora-card-tag">Ready to Analyse</span>
            </div>
            <div class="info-grid">
                {grid_items}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overall_result_section(scoring_result: dict[str, Any]) -> dict[str, float]:
    """Render the clear final conclusion card with 3 distinct verdicts and evidence breakdown."""
    st.markdown('<div id="overall-result"></div>', unsafe_allow_html=True)

    assessment = scoring_result.get("assessment", "INCONCLUSIVE")
    level = scoring_result.get("assessment_level", "neutral")
    score = float(scoring_result.get("trust_score", 50.0))
    show_pct = bool(scoring_result.get("show_score_percentage", False))
    strength = scoring_result.get("evidence_strength", "Weak")
    confidence = scoring_result.get("confidence", "Low")
    uncertainty = scoring_result.get("uncertainty", "High")
    uncertainty_level = scoring_result.get("uncertainty_level", "neutral")
    coverage_pct = float(scoring_result.get("coverage", 0.0)) * 100.0
    model_agreement = scoring_result.get("model_agreement", "Unavailable")
    summary = scoring_result.get("summary", "")
    main_reasons = scoring_result.get("main_reasons") or []
    supporting = scoring_result.get("supporting_evidence") or []
    conflicting = scoring_result.get("conflicting_evidence") or []

    icon_map = {
        "LIKELY AUTHENTIC": "&#9989;",
        "LIKELY AI-GENERATED": "&#129302;",
        "INCONCLUSIVE": "&#128269;",
    }
    icon_html = icon_map.get(assessment, "&#128269;")

    if level == "good":
        bar_bg = "linear-gradient(90deg, #42563A, #739463)"
        card_border = "#42563A"
    elif level == "danger":
        bar_bg = "linear-gradient(90deg, #C65D2E, #E8793E)"
        card_border = "#C65D2E"
    else:
        bar_bg = "linear-gradient(90deg, #73796B, #A7AD9F)"
        card_border = "#C9D9A9"

    strength_level = {"Strong": "good", "Moderate": "warning", "Weak": "neutral"}.get(
        strength, "neutral"
    )

    score_block = (
        f'<div style="font-size:1.9rem;font-weight:800;color:#252A22;line-height:1.1;" class="mono-text">{score:.0f}%</div>'
        if show_pct
        else '<div style="font-size:1.05rem;font-weight:700;color:#73796B;">Inconclusive</div>'
    )

    reasons_html = "".join(
        f"<li style='margin-bottom:0.2rem;'>{html.escape(r)}</li>" for r in main_reasons
    )
    supp_html = (
        "".join(f"<li style='margin-bottom:0.2rem;'>{html.escape(s)}</li>" for s in supporting)
        if supporting
        else "<li style='color:#73796B;'>No strong supporting signals recorded.</li>"
    )
    conf_html = (
        "".join(f"<li style='margin-bottom:0.2rem;'>{html.escape(c)}</li>" for c in conflicting)
        if conflicting
        else "<li style='color:#73796B;'>No conflicting signals detected.</li>"
    )

    st.markdown(
        f"""
        <div class="mythora-card" style="border-color:{card_border};border-width:1.5px;padding:1.5rem 1.65rem;">
            <div class="mythora-card-header" style="margin-bottom:0.85rem;">
                <div>
                    <div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.08em;color:#73796B;font-weight:700;">
                        Final Conclusion
                    </div>
                    <div style="display:flex;align-items:center;gap:0.65rem;margin-top:0.25rem;flex-wrap:wrap;">
                        <span style="font-size:1.65rem;">{icon_html}</span>
                        <span style="font-size:1.55rem;font-weight:800;letter-spacing:-0.02em;color:#252A22;">
                            {html.escape(assessment)}
                        </span>
                        <span class="status-badge {strength_level}">
                            Evidence Strength: {html.escape(strength)}
                        </span>
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.06em;color:#73796B;font-weight:700;">
                        Experimental Indicator
                    </div>
                    {score_block}
                </div>
            </div>
            <div class="progress-track">
                <div class="progress-fill-animated" style="width:{score if show_pct else 50:.1f}%;background:{bar_bg};"></div>
            </div>
            <div style="display:flex;gap:0.45rem;flex-wrap:wrap;margin-bottom:0.8rem;">
                <span class="status-badge neutral">Coverage: {coverage_pct:.0f}%</span>
                <span class="status-badge neutral">Models: {html.escape(model_agreement)}</span>
                <span class="status-badge neutral">Confidence: {html.escape(confidence)}</span>
                <span class="status-badge {html.escape(uncertainty_level)}">Uncertainty: {html.escape(uncertainty)}</span>
            </div>
            <p style="color:#252A22;font-size:0.95rem;margin:0 0 0.85rem 0;line-height:1.6;">
                {html.escape(summary)}
            </p>
            <div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#42563A;margin-bottom:0.25rem;">
                Main Reasons
            </div>
            <ul style="margin:0 0 0.9rem 0;padding-left:1.15rem;color:#252A22;font-size:0.88rem;line-height:1.5;">
                {reasons_html}
            </ul>
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-label">Supporting Evidence</div>
                    <ul style="margin:0.25rem 0 0 0;padding-left:1rem;font-size:0.82rem;color:#252A22;line-height:1.45;">
                        {supp_html}
                    </ul>
                </div>
                <div class="info-item">
                    <div class="info-label">Conflicting Evidence</div>
                    <ul style="margin:0.25rem 0 0 0;padding-left:1rem;font-size:0.82rem;color:#252A22;line-height:1.45;">
                        {conf_html}
                    </ul>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    weights = {
        "huggingface": 0.50,
        "metadata": 0.20,
        "gemini": 0.20,
        "ela": 0.10,
    }
    with st.expander("View technical details — How this conclusion was calculated", expanded=False):
        st.caption(
            "Signals are evaluated independently and combined with transparent weights. "
            "Scores are experimental indicators, not calibrated probabilities."
        )
        for sig in scoring_result.get("signals", []):
            if sig.get("available") and sig.get("score") is not None:
                st.markdown(
                    f"- **{sig.get('label')}**: `{sig['score']:.0f}/100` "
                    f"(effective weight `{float(sig.get('effective_weight', 0.0)) * 100:.0f}%`) — {sig.get('reason', '')}"
                )
            else:
                st.markdown(f"- **{sig.get('label')}**: Unavailable (excluded)")

        st.markdown("---")
        st.caption("Adjust evidence weights:")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            weights["huggingface"] = st.slider("AI Generation", 0.0, 1.0, 0.50, 0.05, key="w_hf")
        with c2:
            weights["metadata"] = st.slider("Image Info", 0.0, 1.0, 0.20, 0.05, key="w_meta")
        with c3:
            weights["gemini"] = st.slider("Visual Review", 0.0, 1.0, 0.20, 0.05, key="w_gem")
        with c4:
            weights["ela"] = st.slider("Image Editing", 0.0, 1.0, 0.10, 0.05, key="w_ela")

    return weights


def _render_probability_bar(ai_prob: float) -> str:
    """Return HTML for a dual-color AI vs Natural Photo probability bar."""
    ai_pct = max(0.0, min(100.0, ai_prob * 100.0))
    auth_pct = 100.0 - ai_pct
    return f"""
    <div style="margin:0.55rem 0;">
        <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:#73796B;margin-bottom:0.25rem;">
            <span>AI Signs: <strong class="mono-text" style="color:#252A22;">{ai_pct:.0f}%</strong></span>
            <span>Natural Photo: <strong class="mono-text" style="color:#252A22;">{auth_pct:.0f}%</strong></span>
        </div>
        <div style="height:8px;border-radius:9999px;background:#E5EBD7;overflow:hidden;border:1px solid rgba(66,86,58,0.18);">
            <div style="width:{ai_pct:.1f}%;height:100%;background:linear-gradient(90deg,#E8793E,#C65D2E);"></div>
        </div>
    </div>
    """


def render_ai_generation_card(ai_result: dict[str, Any] | None) -> None:
    """Render Card 1: AI Generation Analysis."""
    st.markdown('<div id="ai-generation"></div>', unsafe_allow_html=True)

    if not ai_result:
        st.markdown(
            """
            <div class="mythora-card">
                <div class="mythora-card-header">
                    <h3 class="mythora-card-title">&#129302; AI Generation Analysis</h3>
                    <span class="status-badge neutral">Check Unavailable</span>
                </div>
                <p style="color:#73796B;font-size:0.89rem;margin:0;line-height:1.55;">
                    This check could not be completed. No result was fabricated.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    hf_res = ai_result.get("huggingface", {})
    gem_res = ai_result.get("gemini", {})
    comp = ai_result.get("comparison", {})
    hf_ok = hf_res.get("available", False)
    gem_ok = gem_res.get("available", False)

    hf_cls = hf_res.get("classification", "") if hf_ok else ""
    gem_cls = gem_res.get("classification", "") if gem_ok else ""

    if not hf_ok and not gem_ok:
        status_label, status_level = "Could Not Complete", "neutral"
        plain_summary = (
            "Neither automated AI check could complete. Check your model dependencies or API settings."
        )
    elif hf_cls == "AI-Generated":
        if gem_cls == "Potentially Authentic":
            status_label, status_level = "Conflicting Signals", "warning"
            plain_summary = (
                "The automated detector flagged possible AI patterns, while the visual review did not. "
                "Because the signals conflict, treat this result as inconclusive."
            )
        else:
            status_label, status_level = "Possible AI Signs", "danger"
            plain_summary = (
                "The AI detection model found patterns commonly associated with synthetic generation. "
                "Automated checks are probabilistic signals, not final proof."
            )
    elif hf_cls == "Potentially Authentic":
        status_label, status_level = "No AI Signs Detected", "good"
        plain_summary = (
            "The AI detection model did not find strong indicators of synthetic generation."
        )
    else:
        status_label, status_level = "Uncertain", "warning"
        plain_summary = (
            "The image falls in a borderline range with no clear confirmation of AI or camera origin."
        )

    st.markdown(
        f"""
        <div class="mythora-card">
            <div class="mythora-card-header">
                <h3 class="mythora-card-title">&#129302; AI Generation Analysis</h3>
                <span class="status-badge {status_level}">{html.escape(status_label)}</span>
            </div>
            <p style="color:#252A22;font-size:0.9rem;margin:0;line-height:1.55;">
                {html.escape(plain_summary)}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("View technical details", expanded=False):
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown("**Primary AI Classifier**")
            if hf_ok:
                st.markdown(
                    _render_probability_bar(float(hf_res.get("ai_probability", 0.5))),
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Model: `{hf_res.get('model_id')}` ({hf_res.get('device')}) | "
                    f"Result: {hf_res.get('classification')} | "
                    f"Model confidence: {float(hf_res.get('confidence', 0.0)) * 100:.0f}%"
                )
            else:
                st.warning(hf_res.get("error", "AI classifier unavailable."))

        with col2:
            st.markdown("**Supplementary Visual Review**")
            if gem_ok:
                st.markdown(
                    _render_probability_bar(float(gem_res.get("ai_probability", 0.5))),
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Model: `{gem_res.get('model_id')}` | "
                    f"Result: {gem_res.get('classification')} | "
                    f"Model confidence: {float(gem_res.get('confidence', 0.0)) * 100:.0f}%"
                )
                for obs in gem_res.get("visual_observations") or []:
                    st.markdown(f"- {obs}")
                if gem_res.get("reasoning"):
                    st.caption(gem_res["reasoning"])
            else:
                st.info(gem_res.get("error", "Supplementary visual review unavailable."))

        if comp.get("summary"):
            st.caption(f"Cross-check: {comp['summary']}")


def render_image_editing_card(
    ela_result: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
    display_image: Any,
    run_ela_fn: Any,
    file_token: str,
) -> dict[str, Any] | None:
    """Render Card 2: Image Editing Analysis."""
    st.markdown('<div id="image-editing"></div>', unsafe_allow_html=True)

    sw_info = (metadata or {}).get("software", {})
    sw_edited = bool(sw_info.get("is_editing_software"))
    sw_tools = sw_info.get("detected_tools") or []
    ela_pattern = (ela_result or {}).get("explanation", {}).get("pattern_label", "")

    if not ela_result and not sw_edited:
        status_label, status_level = "Check Unavailable", "neutral"
        plain_summary = "Compression and editing analysis could not be completed for this image."
    elif sw_edited:
        status_label, status_level = "Editing Software Noted", "warning"
        tools_str = ", ".join(sw_tools) if sw_tools else (sw_info.get("name") or "editing software")
        plain_summary = (
            f"File metadata mentions {tools_str}. This indicates the image was exported or adjusted "
            "with editing software, which is common for both routine photo touch-ups and heavier edits."
        )
    elif ela_pattern == "Localized Variance":
        status_label, status_level = "Localized Differences", "warning"
        plain_summary = (
            "Compression analysis found localized areas with different error levels. "
            "This can indicate edited regions, though sharp edges, text, or resizing can also cause it."
        )
    elif ela_pattern == "Uniform Compression":
        status_label, status_level = "Consistent Compression", "good"
        plain_summary = (
            "Compression levels look consistent across the image, with no obvious signs of localized splicing."
        )
    else:
        status_label, status_level = "Normal Variations", "neutral"
        plain_summary = (
            "Normal compression variations appear across detailed textures—common in resized photos, "
            "PNG files, and social media downloads."
        )

    st.markdown(
        f"""
        <div class="mythora-card">
            <div class="mythora-card-header">
                <h3 class="mythora-card-title">&#9998;&#65039; Image Editing Analysis</h3>
                <span class="status-badge {status_level}">{html.escape(status_label)}</span>
            </div>
            <p style="color:#252A22;font-size:0.9rem;margin:0;line-height:1.55;">
                {html.escape(plain_summary)}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("View technical details", expanded=False):
        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.1, 0.9], gap="medium")
        with c1:
            quality = st.slider("Recompression Quality (%)", 50, 98, 90, 2, key="ela_quality")
        with c2:
            scale = st.slider("Amplification", 5, 40, 15, 1, key="ela_scale")
        with c3:
            view_mode = st.selectbox("View Mode", ["Heatmap", "Difference Image"], index=0, key="ela_view")
        with c4:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            highlight = st.toggle("Highlight Outliers", value=True, key="ela_highlight")

        ela_key = (file_token, quality, scale, highlight)
        ela_cache = st.session_state.get("ela_cache", {})
        if ela_cache.get("key") != ela_key or "data" not in ela_cache:
            try:
                ela_cache = {
                    "key": ela_key,
                    "data": run_ela_fn(
                        display_image,
                        quality=quality,
                        scale=scale,
                        highlight_regions=highlight,
                    ),
                }
                st.session_state["ela_cache"] = ela_cache
            except Exception as exc:
                st.error(f"Editing analysis failed: {exc}")
                return ela_result

        active_ela = ela_cache.get("data", ela_result)
        if active_ela:
            left_col, right_col = st.columns(2, gap="large")
            with left_col:
                st.image(active_ela["original_rgb"], caption="Original Image", use_container_width=True)
            with right_col:
                proc_img = (
                    active_ela["ela_heatmap"]
                    if view_mode == "Heatmap"
                    else active_ela["ela_image"]
                )
                st.image(proc_img, caption=f"Error Level Analysis ({view_mode})", use_container_width=True)

            for note in active_ela.get("explanation", {}).get("notes", []):
                st.caption(f"• {note}")

        return active_ela

    return ela_result


def render_image_information_card(metadata: dict[str, Any] | None) -> None:
    """Render Card 3: Image Information with plain-English photo and location details."""
    st.markdown('<div id="image-information"></div>', unsafe_allow_html=True)

    if not metadata:
        st.markdown(
            """
            <div class="mythora-card">
                <div class="mythora-card-header">
                    <h3 class="mythora-card-title">&#128247; Image Information</h3>
                    <span class="status-badge neutral">Unavailable</span>
                </div>
                <p style="color:#73796B;font-size:0.89rem;margin:0;line-height:1.55;">
                    Image details could not be read from this file.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    has_exif = bool(metadata.get("has_exif"))
    camera = metadata.get("camera", {})
    timestamps = metadata.get("timestamps", {})
    software = metadata.get("software", {})
    gps = metadata.get("gps", {})

    cam_display = camera.get("display")
    if not cam_display or cam_display == "Not Available":
        cam_display = "Not available"

    taken_on = timestamps.get("original") or "Not available"
    modified_on = timestamps.get("modified") or "Not available"
    sw_display = software.get("name") or "Not detected"

    if not has_exif:
        status_badge = '<span class="status-badge neutral">Photo Details Unavailable</span>'
        intro_html = (
            '<div style="background:#F1F3E6;border:1px solid #C9D9A9;border-radius:12px;'
            'padding:0.85rem 1rem;margin-bottom:0.85rem;">'
            '<div style="font-weight:700;color:#252A22;font-size:0.9rem;margin-bottom:0.2rem;">'
            'Photo Details Unavailable</div>'
            '<p style="color:#73796B;font-size:0.85rem;margin:0;line-height:1.5;">'
            'This image doesn\'t contain camera information or its original capture date. '
            'This is common with screenshots, social media images, and AI-generated images.'
            '</p></div>'
        )
    else:
        status_badge = '<span class="status-badge good">Details Found</span>'
        intro_html = ""

    loc_text = (
        gps.get("location_name")
        or (
            f"Coordinates: {gps.get('latitude'):.5f}, {gps.get('longitude'):.5f}"
            if gps.get("available")
            else "No location information was found in this image."
        )
    )

    st.markdown(
        f"""
        <div class="mythora-card">
            <div class="mythora-card-header">
                <h3 class="mythora-card-title">&#128247; Image Information</h3>
                {status_badge}
            </div>
            {intro_html}
            <div class="info-grid" style="margin-bottom:0.85rem;">
                <div class="info-item">
                    <div class="info-label">Camera</div>
                    <div class="info-value">{html.escape(cam_display)}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Photo taken on</div>
                    <div class="info-value">{html.escape(taken_on)}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Last modified</div>
                    <div class="info-value">{html.escape(modified_on)}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Editing software</div>
                    <div class="info-value">{html.escape(sw_display)}</div>
                </div>
            </div>
            <div style="font-size:0.74rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#73796B;margin-bottom:0.25rem;">
                Location Information
            </div>
            <p style="color:#252A22;font-size:0.88rem;margin:0;line-height:1.5;">
                {html.escape(loc_text)}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if gps.get("available") and pd is not None:
        lat = gps.get("latitude")
        lon = gps.get("longitude")
        if lat is not None and lon is not None:
            st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=12, use_container_width=True)

    with st.expander("View technical details", expanded=False):
        indicators = metadata.get("indicators", {})
        for note in indicators.get("notes", []):
            st.markdown(f"- {note}")

        technical_exif = metadata.get("technical_exif", {})
        container_info = metadata.get("container_info", {})
        if technical_exif:
            st.markdown("#### Technical EXIF Tags")
            if pd is not None:
                st.dataframe(
                    pd.DataFrame([{"Tag": k, "Value": v} for k, v in technical_exif.items()]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.json(technical_exif)
        if container_info:
            st.markdown("#### Container Metadata")
            if pd is not None:
                st.dataframe(
                    pd.DataFrame([{"Key": k, "Value": v} for k, v in container_info.items()]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.json(container_info)


def render_report_download_section(
    pdf_bytes: bytes | None,
    reference_id: str,
    source_filename: str,
    error_msg: str | None = None,
) -> bool:
    """Render export report and Analyse Another Image actions."""
    st.markdown('<div id="export-report"></div>', unsafe_allow_html=True)

    safe_ref = html.escape(reference_id)
    st.markdown(
        f"""
        <div class="mythora-card" style="border-color:#C9D9A9;">
            <div class="mythora-card-header">
                <h3 class="mythora-card-title">&#128196; Export Verification Report</h3>
                <span class="status-badge good">Ref: {safe_ref}</span>
            </div>
            <p style="color:#73796B;font-size:0.88rem;margin:0;line-height:1.5;">
                Download a complete PDF summary of these results, or start a new analysis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if error_msg:
        st.warning(f"PDF report generation unavailable: {error_msg}")

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        if pdf_bytes:
            stem = Path(source_filename).stem or "image"
            out_filename = f"TruthLens_Report_{stem}_{reference_id}.pdf"
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name=out_filename,
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
    with col2:
        reset_clicked = st.button(
            "Analyse Another Image",
            type="secondary",
            use_container_width=True,
            key="analyse_another_btn",
        )

    return reset_clicked


def render_footer() -> None:
    """Render a clean, minimal Mythora footer."""
    st.markdown(
        """
        <div class="mythora-footer">
            <div>
                <strong>Mythora</strong> &bull; AI Image Authenticity Analysis
            </div>
            <div>
                Automated checks provide helpful indicators, not guaranteed proof of authenticity.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_diagnostic_panel(
    metadata: dict[str, Any] | None,
    ela: dict[str, Any] | None,
    ai_detector: dict[str, Any] | None,
    scoring_result: dict[str, Any],
) -> None:
    """Render a developer-only diagnostic panel with raw detector & scoring internals."""
    with st.expander("Developer Diagnostic Panel (Raw Outputs)", expanded=True):
        hf = (ai_detector or {}).get("huggingface", {})
        gem = (ai_detector or {}).get("gemini", {})

        st.markdown("#### Hugging Face")
        st.json(
            {
                "available": hf.get("available", False),
                "status": hf.get("status"),
                "model_id": hf.get("model_id"),
                "id2label": hf.get("id2label"),
                "raw_logits": hf.get("raw_logits"),
                "raw_softmax_probs": hf.get("raw_softmax_probs"),
                "scaled_probs": hf.get("scaled_probs"),
                "temperature": hf.get("temperature"),
                "ai_probability": hf.get("ai_probability"),
                "authentic_probability": hf.get("authentic_probability"),
                "predicted_class": hf.get("predicted_class"),
                "classification": hf.get("classification"),
                "uncertainty": hf.get("uncertainty"),
                "view_spread": hf.get("view_spread"),
                "error": hf.get("error"),
            }
        )

        st.markdown("#### Gemini")
        st.json(
            {
                "available": gem.get("available", False),
                "status": gem.get("status"),
                "raw_classification": gem.get("raw_classification"),
                "classification": gem.get("classification"),
                "ai_likelihood": gem.get("ai_probability"),
                "human_likelihood": gem.get("authentic_probability"),
                "uncertainty": gem.get("uncertainty"),
                "error": gem.get("error"),
            }
        )

        st.markdown("#### Metadata")
        meta_ind = (metadata or {}).get("indicators", {})
        meta_cam = (metadata or {}).get("camera", {})
        meta_sw = (metadata or {}).get("software", {})
        st.json(
            {
                "integrity": meta_ind.get("integrity"),
                "camera_make": meta_cam.get("make"),
                "camera_model": meta_cam.get("model"),
                "availability_score": meta_ind.get("availability_score"),
                "ai_tool_tagged": meta_ind.get("integrity") == "AI Tool Tagged",
                "detected_tools": meta_sw.get("detected_tools"),
                "notes": meta_ind.get("notes"),
            }
        )

        st.markdown("#### ELA")
        st.json(
            {
                "pattern_label": (ela or {}).get("explanation", {}).get("pattern_label"),
                "metrics": (ela or {}).get("metrics"),
                "notes": (ela or {}).get("explanation", {}).get("notes"),
            }
        )

        st.markdown("#### Final Scoring")
        st.json(
            {
                "final_verdict": scoring_result.get("assessment"),
                "trust_score": scoring_result.get("trust_score"),
                "coverage": scoring_result.get("coverage"),
                "signal_std": scoring_result.get("signal_std"),
                "triggered_conditions": scoring_result.get("triggered_conditions"),
                "signals": [
                    {
                        "key": s.get("key"),
                        "available": s.get("available"),
                        "score": s.get("score"),
                        "effective_weight": s.get("effective_weight"),
                        "contribution": s.get("contribution"),
                    }
                    for s in scoring_result.get("signals", [])
                ],
            }
        )
