"""
AutoCheck AI - Streamlit app.

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud, with GEMINI_API_KEY in the app's Secrets.
"""

import hashlib
import mimetypes
import os
from pathlib import Path

import streamlit as st

from auction_extract import AuctionSheet, ExtractionError, extract_sheet_bytes
from report import Report, generate_report
from rules import decode_code, overall_risk, run_checks

# On Streamlit Community Cloud the key lives in st.secrets; locally it is an environment variable.
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

SAMPLES_DIR = Path(__file__).parent / "samples"
ICONS = {"high": "🔴", "medium": "🟠", "low": "🟡", "info": "ℹ️"}

st.set_page_config(page_title="CarVerdict", page_icon="🚗", layout="wide")


# ----------------------------------------------------------------------------
# Loading and analysing
# ----------------------------------------------------------------------------

def analyse_upload(name: str, data: bytes, mime: str) -> dict:
    """Extract, then write the report. If the report fails, the rule-based results still show."""
    sheet = extract_sheet_bytes(data, mime)
    return finish(name, data, mime, sheet, report_path=None)


def load_sample(image_path: Path) -> dict:
    """Samples use saved results, so the demo is instant and uses no API quota for extraction."""
    json_path = image_path.with_suffix(".extracted.json")
    if not json_path.exists():
        raise ExtractionError(f"Missing {json_path.name}. Run: python auction_extract.py samples/{image_path.name}")
    sheet = AuctionSheet.model_validate_json(json_path.read_text(encoding="utf-8"))
    mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    return finish(image_path.name, image_path.read_bytes(), mime, sheet, report_path=image_path.with_suffix(".report.json"))


def finish(name, data, mime, sheet, report_path) -> dict:
    flags = run_checks(sheet)
    report, report_error = None, None
    if report_path and report_path.exists():
        report = Report.model_validate_json(report_path.read_text(encoding="utf-8"))
    else:
        try:
            report = generate_report(sheet, flags)
            if report_path:  # cache sample reports on disk
                report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        except ExtractionError as e:
            report_error = str(e)
    return {"name": name, "data": data, "mime": mime, "sheet": sheet, "flags": flags,
            "report": report, "report_error": report_error}


# ----------------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------------

def show_result(res: dict) -> None:
    sheet, flags = res["sheet"], res["flags"]
    left, right = st.columns([2, 3], gap="large")

    with left:
        st.subheader("Original sheet")
        if res["mime"] == "application/pdf":
            st.info("PDF uploaded. Open your original file to compare with the values on the right.")
        else:
            st.image(res["data"], width="stretch")
        st.caption("Check the extracted values against this sheet. The reader can make mistakes.")

    with right:
        risk = overall_risk(flags)
        {"High": st.error, "Medium": st.warning, "Low": st.success}[risk](f"Overall risk: {risk}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Vehicle", f"{sheet.make or '?'} {sheet.model or ''}".strip())
        c2.metric("Year", sheet.model_year or "?")
        c3.metric("Mileage", f"{sheet.mileage_km:,} km" if sheet.mileage_km else "?")
        c4.metric("Grade", sheet.overall_grade or "?")
        st.caption(
            f"Trim: {sheet.trim_grade_text or '?'} | Engine: {sheet.engine_cc or '?'} cc | "
            f"Interior: {sheet.interior_grade or '?'} | Exterior: {sheet.exterior_grade or 'not printed'} | "
            f"Colour: {sheet.colour or '?'}"
        )

        st.subheader("What we found")
        for f in flags:
            st.markdown(f"{ICONS[f.level]} **{f.title}**  \n{f.detail}")

        report = res["report"]
        st.subheader("Buyer's report")
        if report:
            st.write(report.summary)
            for title, items in [("Main concerns", report.top_concerns),
                                 ("Negotiation points", report.negotiation_points),
                                 ("Questions for the seller", report.questions_for_seller),
                                 ("Check in person", report.verify_in_person)]:
                st.markdown(f"**{title}**")
                for item in items:
                    st.markdown(f"- {item}")
        else:
            st.warning(f"The written report is unavailable right now ({res['report_error']}). The checks above still apply.")

    with st.expander("Damage marks"):
        rows = []
        for m in sheet.damage_marks:
            decoded = ", ".join(f"{d['size'] or ''} {d['meaning']}".strip() for d in decode_code(m.code or ""))
            rows.append({"Code": m.code, "Location": m.location, "Reader's note": m.description, "Decoded": decoded})
        st.dataframe(rows, width="stretch") if rows else st.write("No marks found.")
        st.caption("Code meanings are a simplified guide and can differ between auction houses.")

    with st.expander("Inspector notes and equipment"):
        st.write(sheet.inspector_notes_english or "No notes read.")
        st.write(", ".join(sheet.equipment_features) or "No equipment listed.")

    with st.expander("Raw extracted data"):
        st.json(sheet.model_dump())


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------

st.title("🚗 CarVerdict")
st.write("Upload a used-car auction sheet. Get a plain-language check of its risks and what to ask before you buy.")

with st.sidebar:
    st.header("Try it")
    samples = sorted(SAMPLES_DIR.glob("*.jpg")) + sorted(SAMPLES_DIR.glob("*.png"))
    for sample in samples:
        if st.button(f"Load {sample.stem}", width="stretch"):
            try:
                st.session_state["result"] = load_sample(sample)
            except ExtractionError as e:
                st.error(str(e))
    st.divider()
    st.header("About")
    st.caption(
        "Informational only. This is not a mechanical inspection or professional advice. "
        "Uploaded files are processed in memory and not stored by this app. "
        "Do not upload sheets containing personal information."
    )

uploaded = st.file_uploader("Auction sheet (JPG, PNG, WebP or PDF)", type=["jpg", "jpeg", "png", "webp", "pdf"])
st.caption("Works best with clear, English-language sheets. Japanese sheets are experimental, so check the values against the original.")
if uploaded and st.button("Analyse sheet", type="primary"):
    data = uploaded.getvalue()
    key = hashlib.sha256(data).hexdigest()
    cache = st.session_state.setdefault("cache", {})
    try:
        if key not in cache:
            with st.spinner("Reading the sheet and running checks..."):
                mime = uploaded.type or mimetypes.guess_type(uploaded.name)[0] or ""
                cache[key] = analyse_upload(uploaded.name, data, mime)
        st.session_state["result"] = cache[key]
    except ExtractionError as e:
        st.error(str(e))

if "result" in st.session_state:
    show_result(st.session_state["result"])
else:
    st.info("Upload a sheet above, or load a sample from the sidebar.")
