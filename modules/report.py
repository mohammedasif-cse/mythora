"""PDF forensic verification report generator using ReportLab (TruthLens branding)."""

from datetime import datetime, timezone
from io import BytesIO
from typing import Any
import uuid
from xml.sax.saxutils import escape

from PIL import Image as PILImage


def generate_reference_id() -> str:
    """Generate a unique TruthLens verification reference ID."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    short_uid = uuid.uuid4().hex[:8].upper()
    return f"TL-{date_part}-{short_uid}"


def _esc(value: Any) -> str:
    """Escape text safely for ReportLab Paragraph XML markup."""
    if value is None:
        return "—"
    return escape(str(value))


def _pil_to_rl_image(pil_img: PILImage.Image, max_width_pt: float, max_height_pt: float) -> Any:
    """Convert a PIL Image into a proportionally scaled ReportLab Image flowable."""
    from reportlab.platypus import Image as RLImage

    rgb = pil_img.convert("RGB")
    buf = BytesIO()
    rgb.save(buf, format="PNG")
    buf.seek(0)

    w, h = rgb.size
    if w <= 0 or h <= 0:
        return RLImage(buf, width=max_width_pt, height=max_height_pt)

    scale = min(max_width_pt / float(w), max_height_pt / float(h))
    return RLImage(buf, width=w * scale, height=h * scale)


def generate_report(analysis_results: dict[str, Any]) -> bytes:
    """Generate a downloadable TruthLens PDF verification report.

    Args:
        analysis_results: Dictionary containing ``reference_id``, ``file_info``,
            ``metadata``, ``ela``, ``ai_detector``, and ``scoring``.

    Returns:
        Raw PDF bytes ready for download.

    Raises:
        ImportError: If ``reportlab`` is not installed.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        HRFlowable,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    ref_id = analysis_results.get("reference_id") or generate_reference_id()
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    file_info = analysis_results.get("file_info") or {}
    metadata = analysis_results.get("metadata") or {}
    ela = analysis_results.get("ela") or {}
    ai_detector = analysis_results.get("ai_detector") or {}
    scoring = analysis_results.get("scoring") or {}

    # Color palette
    c_navy = colors.HexColor("#0F172A")
    c_indigo = colors.HexColor("#4F46E5")
    c_cyan = colors.HexColor("#0891B2")
    c_slate = colors.HexColor("#334155")
    c_muted = colors.HexColor("#64748B")
    c_border = colors.HexColor("#CBD5E1")
    c_bg_soft = colors.HexColor("#F8FAFC")
    c_bg_tint = colors.HexColor("#EEF2FF")
    c_bg_warn = colors.HexColor("#FFFBEB")

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "TLTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.white,
        spaceAfter=2,
    )
    s_subtitle = ParagraphStyle(
        "TLSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#CBD5E1"),
    )
    s_section = ParagraphStyle(
        "TLSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=c_navy,
        spaceBefore=12,
        spaceAfter=6,
    )
    s_body = ParagraphStyle(
        "TLBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13.5,
        textColor=c_slate,
        spaceAfter=4,
    )
    s_small = ParagraphStyle(
        "TLSmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.3,
        leading=11.5,
        textColor=c_muted,
    )
    s_cell_hdr = ParagraphStyle(
        "TLCellHdr",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
    )
    s_cell = ParagraphStyle(
        "TLCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=c_slate,
    )

    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=LETTER,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.6 * inch,
        title=f"TruthLens Verification Report - {ref_id}",
        author="TruthLens / Mythora Forensics",
    )

    usable_width = LETTER[0] - 1.2 * inch
    story: list[Any] = []

    # 1. TruthLens Header Banner
    banner_data = [
        [
            Paragraph("TruthLens", s_title),
            Paragraph(
                f"<b>Reference ID:</b> {_esc(ref_id)}<br/>"
                f"<b>Generated:</b> {_esc(generated_utc)}",
                ParagraphStyle(
                    "TLBannerRight",
                    parent=s_subtitle,
                    alignment=2,  # right
                ),
            ),
        ],
        [
            Paragraph("AI Image Verification &amp; Forensic Evidence Report", s_subtitle),
            Paragraph("", s_subtitle),
        ],
    ]
    banner_table = Table(banner_data, colWidths=[usable_width * 0.58, usable_width * 0.42])
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), c_navy),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("SPAN", (0, 1), (1, 1)),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
                ("LINEBELOW", (0, 1), (-1, 1), 3, c_indigo),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 10))

    # 2. Asset Identification Table
    story.append(Paragraph("1. Subject Asset Telemetry", s_section))
    asset_rows = [
        [
            Paragraph("<b>Uploaded Filename</b>", s_cell),
            Paragraph(_esc(file_info.get("filename")), s_cell),
            Paragraph("<b>Format / Mode</b>", s_cell),
            Paragraph(
                f"{_esc(file_info.get('format'))} ({_esc(file_info.get('color_mode'))})",
                s_cell,
            ),
        ],
        [
            Paragraph("<b>Dimensions</b>", s_cell),
            Paragraph(_esc(file_info.get("dimensions")), s_cell),
            Paragraph("<b>File Size</b>", s_cell),
            Paragraph(_esc(file_info.get("file_size")), s_cell),
        ],
    ]
    asset_table = Table(
        asset_rows,
        colWidths=[usable_width * 0.2, usable_width * 0.35, usable_width * 0.18, usable_width * 0.27],
    )
    asset_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), c_bg_soft),
                ("GRID", (0, 0), (-1, -1), 0.5, c_border),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(asset_table)

    # 3. Overall Trust Score & Evidence Contributions
    story.append(Paragraph("2. Overall Trust Score &amp; Signal Contributions", s_section))
    trust_score = scoring.get("trust_score", 50.0)
    show_pct = scoring.get("show_score_percentage", True)
    assessment = scoring.get("assessment", "INCONCLUSIVE")
    strength = scoring.get("evidence_strength", "Weak")
    confidence = scoring.get("confidence", "Moderate")
    uncertainty = scoring.get("uncertainty", "Moderate")
    coverage_pct = float(scoring.get("coverage", 0.0)) * 100.0
    score_str = f"{trust_score:.1f} / 100 (Experimental)" if show_pct else "Inconclusive"

    score_banner = Table(
        [
            [
                Paragraph(
                    f"<b>Experimental Indicator:</b> <font size='12' color='#42563A'><b>{_esc(score_str)}</b></font><br/>"
                    f"<b>Final Verdict:</b> {_esc(assessment)}<br/>"
                    f"<b>Evidence Strength:</b> {_esc(strength)}",
                    s_body,
                ),
                Paragraph(
                    f"<b>Confidence:</b> {_esc(confidence)}<br/>"
                    f"<b>Uncertainty:</b> {_esc(uncertainty)}<br/>"
                    f"<b>Weight Coverage:</b> {coverage_pct:.0f}%",
                    s_body,
                ),
            ]
        ],
        colWidths=[usable_width * 0.58, usable_width * 0.42],
    )
    score_banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), c_bg_tint),
                ("BOX", (0, 0), (-1, -1), 0.8, c_indigo),
                ("PADDING", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(score_banner)
    story.append(Spacer(1, 6))
    if scoring.get("summary"):
        story.append(Paragraph(_esc(scoring["summary"]), s_small))
        story.append(Spacer(1, 6))

    contrib_rows = [
        [
            Paragraph("Evidence Signal", s_cell_hdr),
            Paragraph("Score", s_cell_hdr),
            Paragraph("Eff. Weight", s_cell_hdr),
            Paragraph("Contribution", s_cell_hdr),
            Paragraph("Rationale", s_cell_hdr),
        ]
    ]
    for sig in scoring.get("signals", []):
        avail = sig.get("available", False)
        sc_text = f"{sig['score']:.1f}/100" if avail and sig.get("score") is not None else "Excluded"
        wt_text = f"{float(sig.get('effective_weight', 0.0)) * 100:.0f}%" if avail else "0%"
        ct_text = f"+{float(sig.get('contribution', 0.0)):.1f}" if avail else "—"
        contrib_rows.append(
            [
                Paragraph(_esc(sig.get("label")), s_cell),
                Paragraph(sc_text, s_cell),
                Paragraph(wt_text, s_cell),
                Paragraph(ct_text, s_cell),
                Paragraph(_esc(sig.get("reason")), s_cell),
            ]
        )

    contrib_table = Table(
        contrib_rows,
        colWidths=[
            usable_width * 0.18,
            usable_width * 0.11,
            usable_width * 0.11,
            usable_width * 0.12,
            usable_width * 0.48,
        ],
        repeatRows=1,
    )
    contrib_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), c_navy),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_bg_soft]),
                ("GRID", (0, 0), (-1, -1), 0.5, c_border),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(contrib_table)

    # 4. Image Metadata Findings
    story.append(Paragraph("3. Image Metadata &amp; Provenance Findings", s_section))
    meta_ind = metadata.get("indicators", {})
    meta_cam = metadata.get("camera", {})
    meta_ts = metadata.get("timestamps", {})
    meta_sw = metadata.get("software", {})
    meta_gps = metadata.get("gps", {})

    gps_text = "Not Embedded"
    if meta_gps.get("available"):
        loc = meta_gps.get("location_name") or "Location lookup unavailable"
        gps_text = f"{meta_gps.get('latitude'):.5f}, {meta_gps.get('longitude'):.5f} ({loc})"

    meta_rows = [
        [
            Paragraph("<b>Availability / Integrity</b>", s_cell),
            Paragraph(
                f"{_esc(meta_ind.get('availability'))} / {_esc(meta_ind.get('integrity'))}",
                s_cell,
            ),
            Paragraph("<b>Camera</b>", s_cell),
            Paragraph(_esc(meta_cam.get("display")), s_cell),
        ],
        [
            Paragraph("<b>Original Capture</b>", s_cell),
            Paragraph(_esc(meta_ts.get("original") or "Not Available"), s_cell),
            Paragraph("<b>Modified Date</b>", s_cell),
            Paragraph(_esc(meta_ts.get("modified") or "Not Available"), s_cell),
        ],
        [
            Paragraph("<b>Software Tag</b>", s_cell),
            Paragraph(_esc(meta_sw.get("name") or "Not Available"), s_cell),
            Paragraph("<b>GPS Coordinates</b>", s_cell),
            Paragraph(_esc(gps_text), s_cell),
        ],
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[usable_width * 0.2, usable_width * 0.3, usable_width * 0.18, usable_width * 0.32],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), c_bg_soft),
                ("GRID", (0, 0), (-1, -1), 0.5, c_border),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(meta_table)
    for note in meta_ind.get("notes", []):
        story.append(Paragraph(f"&bull; {_esc(note)}", s_small))

    # 5. Error Level Analysis (ELA) Visualization & Telemetry
    story.append(Paragraph("4. Error Level Analysis (ELA) Visualization", s_section))
    if ela and ela.get("ela_heatmap") is not None:
        ela_params = ela.get("parameters", {})
        ela_metrics = ela.get("metrics", {})
        ela_expl = ela.get("explanation", {})

        img_w = usable_width * 0.46
        img_h = 2.2 * inch
        orig_rl = _pil_to_rl_image(ela["original_rgb"], img_w, img_h)
        heat_rl = _pil_to_rl_image(ela["ela_heatmap"], img_w, img_h)

        vis_table = Table(
            [
                [
                    Paragraph("<b>Original Input (RGB)</b>", s_cell),
                    Paragraph(
                        f"<b>ELA Heatmap (Q{ela_params.get('quality', 90)}%, {ela_params.get('scale', 15)}x)</b>",
                        s_cell,
                    ),
                ],
                [orig_rl, heat_rl],
            ],
            colWidths=[usable_width * 0.5, usable_width * 0.5],
        )
        vis_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BACKGROUND", (0, 0), (-1, 0), c_bg_soft),
                    ("BOX", (0, 0), (-1, -1), 0.5, c_border),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, c_border),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(vis_table)
        story.append(Spacer(1, 6))
        story.append(
            Paragraph(
                f"<b>Pattern:</b> {_esc(ela_expl.get('pattern_label'))} &nbsp;|&nbsp; "
                f"<b>Mean Error:</b> {ela_metrics.get('global_mean_error', 0):.2f} &nbsp;|&nbsp; "
                f"<b>Tile Std Dev:</b> {ela_metrics.get('tile_std_error', 0):.2f} &nbsp;|&nbsp; "
                f"<b>Elevated Tiles:</b> {ela_metrics.get('elevated_tile_count', 0)}",
                s_body,
            )
        )
        for note in ela_expl.get("notes", [])[:2]:
            story.append(Paragraph(f"&bull; {_esc(note)}", s_small))
    else:
        story.append(Paragraph("ELA visualization was not available for this report.", s_small))

    # 6. AI Detection & Gemini Vision Analysis
    story.append(Paragraph("5. AI-Generation Detection &amp; Gemini Vision Summary", s_section))
    hf_res = ai_detector.get("huggingface", {})
    gem_res = ai_detector.get("gemini", {})

    if hf_res.get("available"):
        hf_summary = (
            f"<b>Classification:</b> {_esc(hf_res.get('classification'))}<br/>"
            f"<b>AI Probability:</b> {float(hf_res.get('ai_probability', 0.0)) * 100:.1f}% &nbsp;|&nbsp; "
            f"<b>Authentic:</b> {float(hf_res.get('authentic_probability', 0.0)) * 100:.1f}%<br/>"
            f"<b>Confidence:</b> {float(hf_res.get('confidence', 0.0)) * 100:.1f}% &nbsp;|&nbsp; "
            f"<b>Uncertainty:</b> {_esc(hf_res.get('uncertainty'))}"
        )
    else:
        hf_summary = f"<b>Unavailable:</b> {_esc(hf_res.get('error', 'Not run'))}"

    if gem_res.get("available"):
        obs_str = "<br/>".join(
            f"&bull; {_esc(o)}" for o in (gem_res.get("visual_observations") or [])
        )
        gem_summary = (
            f"<b>Classification:</b> {_esc(gem_res.get('classification'))}<br/>"
            f"<b>AI Likelihood:</b> {float(gem_res.get('ai_probability', 0.0)) * 100:.1f}% &nbsp;|&nbsp; "
            f"<b>Confidence:</b> {float(gem_res.get('confidence', 0.0)) * 100:.1f}% &nbsp;|&nbsp; "
            f"<b>Uncertainty:</b> {_esc(gem_res.get('uncertainty'))}<br/>"
            f"<b>Reasoning:</b> {_esc(gem_res.get('reasoning'))}<br/>"
            f"{obs_str}"
        )
    else:
        gem_summary = f"<b>Unavailable:</b> {_esc(gem_res.get('error', 'Not run'))}"

    ai_table = Table(
        [
            [
                Paragraph(f"Hugging Face ({_esc(hf_res.get('model_id', 'ViT'))})", s_cell_hdr),
                Paragraph(f"Gemini Vision ({_esc(gem_res.get('model_id', 'Gemini'))})", s_cell_hdr),
            ],
            [
                Paragraph(hf_summary, s_cell),
                Paragraph(gem_summary, s_cell),
            ],
        ],
        colWidths=[usable_width * 0.45, usable_width * 0.55],
    )
    ai_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), c_cyan),
                ("BACKGROUND", (0, 1), (-1, 1), c_bg_soft),
                ("GRID", (0, 0), (-1, -1), 0.5, c_border),
                ("PADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(ai_table)

    # 7. Technical Limitations & Disclaimer
    story.append(Spacer(1, 10))
    disclaimer_table = Table(
        [
            [
                Paragraph(
                    "<b>Technical Limitations &amp; Forensic Disclaimer</b><br/>"
                    "This TruthLens report aggregates automated metadata inspection, Error Level Analysis (ELA), "
                    "a pretrained Vision Transformer classifier, and Vision-Language Model observations. "
                    "None of these signals constitute conclusive proof of image authenticity, authorship, or tampering. "
                    "EXIF metadata may be stripped by legitimate platforms; ELA highlights compression-error variance "
                    "rather than manipulation directly; and AI detectors produce probabilistic estimates that can be "
                    "affected by resizing, re-encoding, artistic styles, or newer generative models. "
                    "Use this report strictly as an investigative aid alongside human verification.",
                    s_small,
                )
            ]
        ],
        colWidths=[usable_width],
    )
    disclaimer_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), c_bg_warn),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#F59E0B")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(disclaimer_table)

    def _draw_footer(canvas_obj: Any, doc_obj: Any) -> None:
        canvas_obj.saveState()
        canvas_obj.setFont("Helvetica", 7.5)
        canvas_obj.setFillColor(c_muted)
        canvas_obj.drawString(
            0.6 * inch,
            0.35 * inch,
            f"TruthLens Verification Report  |  Ref: {ref_id}  |  Advisory Use Only",
        )
        canvas_obj.drawRightString(
            LETTER[0] - 0.6 * inch,
            0.35 * inch,
            f"Page {doc_obj.page}",
        )
        canvas_obj.restoreState()

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    pdf_bytes = pdf_buffer.getvalue()
    pdf_buffer.close()
    return pdf_bytes
