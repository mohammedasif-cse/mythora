"""EXIF, container, and GPS metadata extraction module for Mythora."""

from datetime import datetime
import math
import re
from typing import Any

from PIL import ExifTags, Image
import streamlit as st

try:
    from geopy.geocoders import Nominatim
except ImportError:  # pragma: no cover - optional runtime fallback
    Nominatim = None  # type: ignore[assignment]

EXIF_IFD_TAG = getattr(ExifTags.IFD, "Exif", 0x8769)
GPS_IFD_TAG = getattr(ExifTags.IFD, "GPSInfo", 0x8825)

EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "lightroom",
    "gimp",
    "affinity",
    "illustrator",
    "canva",
    "snapseed",
    "pixlr",
    "pixelmator",
    "capture one",
    "darktable",
    "paint.net",
    "corel",
    "procreate",
    "fotor",
    "remini",
    "facetune",
)

AI_SOFTWARE_KEYWORDS = (
    "midjourney",
    "dall-e",
    "dalle",
    "stable diffusion",
    "comfyui",
    "automatic1111",
    "invokeai",
    "firefly",
    "imagen",
    "leonardo",
    "novelai",
    "flux",
)


def _to_float(value: Any) -> float | None:
    """Safely convert an EXIF rational, tuple, int, or float to float."""
    try:
        if isinstance(value, tuple) and len(value) == 2:
            num, den = value
            if den == 0:
                return None
            result = float(num) / float(den)
        else:
            result = float(value)
        if math.isnan(result) or math.isinf(result):
            return None
        return result
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _sanitize_value(value: Any, max_len: int = 180) -> str:
    """Convert an arbitrary EXIF or info value into a clean, bounded string."""
    if value is None:
        return "—"
    if isinstance(value, bytes):
        if len(value) > 256:
            return f"<binary data: {len(value)} bytes>"
        decoded = value.decode("utf-8", errors="replace").replace("\x00", "").strip()
        if not decoded:
            return f"<binary data: {len(value)} bytes>"
        text = decoded
    elif isinstance(value, (list, tuple)):
        if len(value) > 8:
            preview = ", ".join(_sanitize_value(v, max_len=32) for v in value[:6])
            return f"[{preview}, ... ({len(value)} items)]"
        text = ", ".join(_sanitize_value(v, max_len=48) for v in value)
    else:
        num = getattr(value, "numerator", None)
        den = getattr(value, "denominator", None)
        if num is not None and den is not None:
            if den == 0:
                return "0"
            if den == 1:
                text = str(num)
            else:
                text = f"{num}/{den} ({num / den:.4g})"
        else:
            text = str(value).replace("\x00", "").strip()

    if len(text) > max_len:
        return f"{text[:max_len - 3]}..."
    return text or "—"


def _clean_text(value: Any) -> str | None:
    """Return a stripped non-empty string or None."""
    if value is None:
        return None
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    cleaned = text.replace("\x00", "").strip()
    return cleaned if cleaned else None


def _format_exif_timestamp(raw_ts: Any) -> tuple[str | None, datetime | None]:
    """Parse EXIF timestamp 'YYYY:MM:DD HH:MM:SS' into display string and datetime."""
    cleaned = _clean_text(raw_ts)
    if not cleaned:
        return None, None

    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d"):
        try:
            dt = datetime.strptime(cleaned[:19], fmt)
            return dt.strftime("%Y-%m-%d %H:%M:%S"), dt
        except ValueError:
            continue

    return cleaned, None


def _dms_to_decimal(dms: Any, ref: Any) -> float | None:
    """Convert EXIF GPS DMS sequence and hemisphere ref to signed decimal degrees."""
    if not isinstance(dms, (list, tuple)) or len(dms) != 3:
        return None

    degrees = _to_float(dms[0])
    minutes = _to_float(dms[1])
    seconds = _to_float(dms[2])
    if degrees is None or minutes is None or seconds is None:
        return None

    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    ref_str = (_clean_text(ref) or "").upper()
    if ref_str in ("S", "W"):
        decimal = -abs(decimal)
    elif ref_str in ("N", "E"):
        decimal = abs(decimal)

    return decimal


def _format_dms(lat: float, lon: float) -> str:
    """Format decimal latitude and longitude into human-readable DMS notation."""

    def _fmt_single(val: float, pos_hemi: str, neg_hemi: str) -> str:
        hemi = pos_hemi if val >= 0 else neg_hemi
        abs_val = abs(val)
        deg = int(abs_val)
        rem_min = (abs_val - deg) * 60.0
        mins = int(rem_min)
        secs = (rem_min - mins) * 60.0
        return f"{deg}° {mins:02d}' {secs:04.1f}\" {hemi}"

    return f"{_fmt_single(lat, 'N', 'S')}, {_fmt_single(lon, 'E', 'W')}"


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_reverse_geocode(lat_round: float, lon_round: float) -> tuple[str | None, str]:
    """Cached Nominatim reverse-geocoding lookup."""
    if Nominatim is None:
        return None, "geopy_unavailable"

    try:
        geolocator = Nominatim(user_agent="mythora-image-forensics/0.1", timeout=4)
        location = geolocator.reverse((lat_round, lon_round), exactly_one=True, language="en")
        if location and getattr(location, "address", None):
            return str(location.address), "resolved"
        return None, "no_match"
    except Exception:
        return None, "lookup_failed"


def _resolve_location_name(lat: float, lon: float) -> tuple[str | None, str]:
    """Reverse-geocode coordinates into a readable location name."""
    return _cached_reverse_geocode(round(lat, 4), round(lon, 4))


def _detect_software_signals(
    exif_software: str | None, container_info: dict[str, str]
) -> dict[str, Any]:
    """Identify editing or AI-generation software from EXIF and container software tags."""
    software_candidates: list[str] = []
    if exif_software:
        software_candidates.append(exif_software)

    # Scan only software/generator fields (never photo captions like Description/Comment)
    for key in ("Software", "CreatorTool", "parameters"):
        if key in container_info:
            software_candidates.append(container_info[key])

    xmp_text = container_info.get("XML:com.adobe.xmp", "")
    if xmp_text:
        for tag in ("CreatorTool", "SoftwareAgent"):
            for m in re.finditer(rf"{tag}>([^<]+)<", xmp_text):
                software_candidates.append(m.group(1).strip())

    combined_lower = " ".join(software_candidates).lower()
    detected_editing = [
        kw.title()
        for kw in EDITING_SOFTWARE_KEYWORDS
        if re.search(rf"\b{re.escape(kw)}\b", combined_lower)
    ]
    detected_ai = [
        kw.title()
        for kw in AI_SOFTWARE_KEYWORDS
        if re.search(rf"\b{re.escape(kw)}\b", combined_lower)
    ]

    display_software = exif_software
    if not display_software:
        for key in ("Software", "CreatorTool"):
            if key in container_info:
                display_software = container_info[key]
                break
        if not display_software and "XML:com.adobe.xmp" in container_info:
            match = re.search(
                r"CreatorTool>([^<]+)<", container_info["XML:com.adobe.xmp"]
            )
            if match:
                display_software = match.group(1).strip()

    return {
        "name": display_software,
        "is_editing_software": bool(detected_editing or detected_ai),
        "detected_tools": list(dict.fromkeys(detected_ai + detected_editing)),
        "has_ai_signature": bool(detected_ai),
    }


def _evaluate_indicators(
    has_exif: bool,
    tag_count: int,
    camera_make: str | None,
    camera_model: str | None,
    orig_dt: datetime | None,
    mod_dt: datetime | None,
    orig_str: str | None,
    mod_str: str | None,
    software_info: dict[str, Any],
    gps_available: bool,
    image_format: str | None,
) -> dict[str, Any]:
    """Compute metadata availability and forensic integrity indicators."""
    notes: list[str] = []

    score = 0
    if has_exif and tag_count > 0:
        score += 1
    if camera_make or camera_model:
        score += 1
    if orig_str or mod_str:
        score += 1
    if gps_available:
        score += 1

    if score == 0:
        availability = "None"
        avail_level = "danger"
    elif score == 1:
        availability = "Minimal"
        avail_level = "warning"
    elif score in (2, 3):
        availability = "Partial"
        avail_level = "good" if camera_make or orig_str else "warning"
    else:
        availability = "Rich"
        avail_level = "good"

    if not has_exif or tag_count == 0:
        integrity = "Stripped / Missing"
        integrity_level = "warning" if (image_format or "").upper() in ("PNG", "WEBP") else "danger"
        notes.append(
            "No EXIF metadata header found. Common in AI-generated images, screenshots, or social-media exports."
        )
    elif software_info["has_ai_signature"]:
        integrity = "AI Tool Tagged"
        integrity_level = "danger"
        tools = ", ".join(software_info["detected_tools"])
        notes.append(f"Detected synthetic/AI generation software signature: {tools}.")
    elif orig_dt and mod_dt and mod_dt < orig_dt:
        integrity = "Anomalous"
        integrity_level = "danger"
        notes.append(
            "Modification timestamp precedes original capture timestamp, indicating possible clock skew or metadata tampering."
        )
    elif software_info["is_editing_software"]:
        integrity = "Edited / Software Tagged"
        integrity_level = "warning"
        tools = ", ".join(software_info["detected_tools"])
        notes.append(f"Image metadata references editing software ({tools}).")
    elif orig_dt and mod_dt and mod_dt > orig_dt:
        integrity = "Modified Post-Capture"
        integrity_level = "warning"
        notes.append(
            "File modification date is later than original capture date, suggesting post-processing or re-saving."
        )
    else:
        integrity = "Consistent"
        integrity_level = "good"
        notes.append("EXIF structure and available timestamps appear internally consistent.")

    if camera_make or camera_model:
        notes.append("Camera hardware identification tags are present.")
    elif has_exif:
        notes.append("Camera manufacturer/model tags are absent despite EXIF presence.")

    if gps_available:
        notes.append("Embedded GPS coordinates were extracted from the image.")

    return {
        "availability": availability,
        "availability_level": avail_level,
        "availability_score": score,
        "integrity": integrity,
        "integrity_level": integrity_level,
        "notes": notes,
    }


def extract_metadata(image: Image.Image) -> dict[str, Any]:
    """Extract EXIF, camera, timestamp, software, and GPS metadata from a PIL Image.

    Args:
        image: Opened PIL Image instance.

    Returns:
        Structured metadata dictionary safe for UI rendering and downstream scoring.
    """
    warnings: list[str] = []
    technical_exif: dict[str, str] = {}
    exif_ifd_dict: dict[str, Any] = {}
    gps_ifd_dict: dict[str, Any] = {}
    top_ifd_dict: dict[str, Any] = {}

    try:
        exif_obj = image.getexif()
    except Exception as exc:
        exif_obj = None
        warnings.append(f"Could not read primary EXIF header: {exc}")

    if exif_obj:
        for tag_id, value in exif_obj.items():
            tag_name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
            top_ifd_dict[tag_name] = value
            technical_exif[tag_name] = _sanitize_value(value)

        try:
            sub_exif = exif_obj.get_ifd(EXIF_IFD_TAG)
            if isinstance(sub_exif, dict):
                for tag_id, value in sub_exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, f"ExifTag_{tag_id}")
                    exif_ifd_dict[tag_name] = value
                    technical_exif[tag_name] = _sanitize_value(value)
        except Exception as exc:
            warnings.append(f"Partial error reading Exif Sub-IFD: {exc}")

        try:
            sub_gps = exif_obj.get_ifd(GPS_IFD_TAG)
            if isinstance(sub_gps, dict):
                for tag_id, value in sub_gps.items():
                    tag_name = ExifTags.GPSTAGS.get(tag_id, f"GPSTag_{tag_id}")
                    gps_ifd_dict[tag_name] = value
                    technical_exif[f"GPS.{tag_name}"] = _sanitize_value(value)
        except Exception as exc:
            warnings.append(f"Partial error reading GPS Sub-IFD: {exc}")

    container_info: dict[str, str] = {}
    if getattr(image, "info", None):
        for key, value in image.info.items():
            if key == "exif":
                continue
            container_info[str(key)] = _sanitize_value(value, max_len=240)

    camera_make = _clean_text(top_ifd_dict.get("Make"))
    camera_model = _clean_text(top_ifd_dict.get("Model"))
    lens_model = _clean_text(
        exif_ifd_dict.get("LensModel") or exif_ifd_dict.get("LensMake")
    )

    if camera_make and camera_model:
        if camera_model.lower().startswith(camera_make.lower()):
            camera_display = camera_model
        else:
            camera_display = f"{camera_make} {camera_model}"
    else:
        camera_display = camera_make or camera_model or "Not Available"

    orig_str, orig_dt = _format_exif_timestamp(
        exif_ifd_dict.get("DateTimeOriginal") or exif_ifd_dict.get("DateTimeDigitized")
    )
    digitized_str, _ = _format_exif_timestamp(exif_ifd_dict.get("DateTimeDigitized"))
    mod_str, mod_dt = _format_exif_timestamp(top_ifd_dict.get("DateTime"))

    exif_software = _clean_text(top_ifd_dict.get("Software"))
    software_info = _detect_software_signals(exif_software, container_info)

    lat = _dms_to_decimal(
        gps_ifd_dict.get("GPSLatitude"), gps_ifd_dict.get("GPSLatitudeRef")
    )
    lon = _dms_to_decimal(
        gps_ifd_dict.get("GPSLongitude"), gps_ifd_dict.get("GPSLongitudeRef")
    )

    gps_available = (
        lat is not None
        and lon is not None
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )

    altitude_m = _to_float(gps_ifd_dict.get("GPSAltitude"))
    if altitude_m is not None and gps_ifd_dict.get("GPSAltitudeRef") == 1:
        altitude_m = -abs(altitude_m)

    if gps_available and lat is not None and lon is not None:
        dms_str = _format_dms(lat, lon)
        location_name, lookup_status = _resolve_location_name(lat, lon)
    else:
        lat = None
        lon = None
        dms_str = None
        location_name = None
        lookup_status = "no_gps"

    has_exif = len(technical_exif) > 0
    indicators = _evaluate_indicators(
        has_exif=has_exif,
        tag_count=len(technical_exif),
        camera_make=camera_make,
        camera_model=camera_model,
        orig_dt=orig_dt,
        mod_dt=mod_dt,
        orig_str=orig_str,
        mod_str=mod_str,
        software_info=software_info,
        gps_available=gps_available,
        image_format=getattr(image, "format", None),
    )

    return {
        "has_exif": has_exif,
        "tag_count": len(technical_exif),
        "camera": {
            "make": camera_make,
            "model": camera_model,
            "lens": lens_model,
            "display": camera_display,
        },
        "timestamps": {
            "original": orig_str,
            "digitized": digitized_str,
            "modified": mod_str,
        },
        "software": software_info,
        "gps": {
            "available": gps_available,
            "latitude": lat,
            "longitude": lon,
            "altitude_m": altitude_m,
            "dms": dms_str,
            "location_name": location_name,
            "lookup_status": lookup_status,
        },
        "indicators": indicators,
        "technical_exif": dict(sorted(technical_exif.items())),
        "container_info": dict(sorted(container_info.items())),
        "warnings": warnings,
    }
