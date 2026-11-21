"""
Extraction step: auction sheet (image or PDF) -> validated JSON, using Gemini.

CLI test:
    python auction_extract.py samples/sample1.jpg
It prints the JSON and saves it next to the input as <name>.extracted.json
"""

import json
import mimetypes
import os
import sys
import time
from pathlib import Path
from typing import List, Literal, Optional

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, ValidationError

# Tried in order. 2.5-flash was not available on your key, so 3.5 goes first.
# Force one with the MODEL environment variable.
_env_model = os.environ.get("MODEL")
MODELS = [_env_model] if _env_model else ["gemini-3.5-flash", "gemini-2.5-flash"]

ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp", "application/pdf"}


class ExtractionError(Exception):
    """Anything that goes wrong talking to Gemini. The message is safe to show the user."""


# ---------------------------------------------------------------------------
# Schema. Optional fields have no default on purpose: the model must write an
# explicit null instead of leaving a field out. Chassis numbers / VINs are
# intentionally NOT extracted. Severity is NOT extracted either: rules.py
# derives it from the printed damage codes, so it is transparent.
# ---------------------------------------------------------------------------

class DamageMark(BaseModel):
    code: Optional[str] = Field(
        ..., description="Marking code exactly as printed on the vehicle diagram, e.g. A2, U1, W1, S1, C2, XX. Null if none."
    )
    location: Optional[str] = Field(
        ..., description="Body area in English, e.g. 'front bumper', 'rear left door', 'roof'."
    )
    description: str = Field(
        ..., description="Plain-English meaning of the mark, e.g. 'scratch', 'dent', 'rust'."
    )


class AuctionSheet(BaseModel):
    auction_house: Optional[str] = Field(..., description="Name of the auction, if printed.")
    auction_date: Optional[str] = Field(..., description="Date as printed, ISO format (YYYY-MM-DD) if possible.")
    lot_number: Optional[str] = Field(..., description="Lot / exhibit number.")

    make: Optional[str] = Field(..., description="e.g. Toyota")
    model: Optional[str] = Field(..., description="e.g. Vitz")
    trim_grade_text: Optional[str] = Field(..., description="Trim or model grade text, e.g. 'ZX'.")
    model_year: Optional[int] = Field(..., description="Year of manufacture or first registration year (Gregorian, e.g. 2009).")
    mileage_km: Optional[int] = Field(..., description="Odometer reading. Copy the digits exactly. Convert to km only if the sheet says miles.")
    mileage_unit_on_sheet: Optional[Literal["km", "miles"]] = Field(..., description="Unit printed on the sheet.")
    engine_cc: Optional[int] = Field(..., description="Engine displacement in cc.")
    transmission: Optional[str] = Field(..., description="As printed, e.g. 'AT', 'FAT', 'CVT', 'MT'.")
    fuel_type: Optional[str] = Field(..., description="Petrol, diesel, hybrid, etc., if shown.")
    colour: Optional[str] = Field(..., description="Body colour in English.")

    overall_grade: Optional[str] = Field(..., description="Overall grade as printed, e.g. '4', '3.5', 'R', 'RA'.")
    interior_grade: Optional[str] = Field(..., description="Interior grade as printed (a letter), only if printed.")
    exterior_grade: Optional[str] = Field(..., description="Exterior grade as printed (a letter), only if printed. Otherwise null.")

    damage_marks: List[DamageMark] = Field(..., description="Every marking on the diagram. Empty list if none.")
    repair_noted_on_sheet: Optional[bool] = Field(
        ..., description=(
            "True only if the sheet explicitly states repair/accident history (overall grade R or RA, or a written repair note). "
            "False only if the sheet explicitly says there is no repair history. Null if the sheet says nothing about it."
        )
    )
    inspector_notes_original: Optional[str] = Field(..., description="Inspector comments exactly as printed (original language).")
    inspector_notes_english: Optional[str] = Field(..., description="English translation of the inspector comments.")
    equipment_features: List[str] = Field(..., description="Listed equipment in English. Short names, no duplicates. Empty if none.")

    starting_price: Optional[float] = Field(..., description="Starting or reserve price if printed.")
    price_currency: Optional[str] = Field(..., description="Currency of the price, e.g. 'JPY'. Null if not shown.")

    uncertain_fields: List[str] = Field(
        ..., description=(
            "Names of fields above where a digit, letter or code was small, blurry or ambiguous. "
            "Flag generously: it is better to flag too many than too few."
        )
    )
    sheet_language: Optional[str] = Field(..., description="Main language on the sheet, e.g. 'Japanese', 'English'.")


SYSTEM_PROMPT = """You are a careful data-extraction tool for used-car auction sheets.

Rules:
- Extract ONLY what is visibly printed or marked on the sheet. Never guess or infer.
- If a field is not visible or you cannot read it, return null (or an empty list). Do not make up values.
- Copy numbers and codes exactly as printed. If a digit or code is unclear, still give your best reading but list the field in uncertain_fields.
- Translate non-English text to English; keep the original text for inspector notes.
- Do NOT extract chassis numbers, VINs, or any personal information.
- You are extracting data, not judging the car. Do not add opinions. Do not rate damage severity."""


# ---------------------------------------------------------------------------
# Gemini access (shared with report.py)
# ---------------------------------------------------------------------------

def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ExtractionError(
            "No API key found. Set the GEMINI_API_KEY environment variable "
            "(free key: https://aistudio.google.com/apikey)."
        )
    return genai.Client(api_key=api_key)


def call_gemini(contents, config) -> str:
    """Call Gemini with model fallback and retry. Returns the response text."""
    client = get_client()
    last_error = None
    for model in MODELS:
        for attempt in range(3):
            try:
                response = client.models.generate_content(model=model, contents=contents, config=config)
                if not response.text:
                    raise ExtractionError("Gemini returned an empty response (it may have been blocked).")
                return response.text
            except errors.APIError as e:
                last_error = e
                if e.code == 503 and attempt < 2:  # overloaded: wait and retry
                    time.sleep(3 * (attempt + 1))
                    continue
                if e.code == 404:  # model not available to this key: try the next one
                    break
                if e.code == 429:
                    raise ExtractionError("Free-tier rate limit or daily quota reached. Wait a minute and try again.") from e
                raise ExtractionError(f"Gemini error {e.code}: {e}") from e
    raise ExtractionError(f"No Gemini model worked. Last error: {last_error}")


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def clean(sheet: AuctionSheet) -> AuctionSheet:
    """Remove duplicate / overlapping equipment entries, e.g. 'Sunroof' vs 'Sunroof / roof rails'."""
    seen, unique = set(), []
    for item in sheet.equipment_features:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(item.strip())
    sheet.equipment_features = [
        item for item in unique
        if not any(item.lower() != other.lower() and item.lower() in other.lower() for other in unique)
    ]
    return sheet


def extract_sheet_bytes(data: bytes, mime: str) -> AuctionSheet:
    if mime not in ALLOWED_MIME:
        raise ExtractionError("Unsupported file type. Use a JPG, PNG, WebP or PDF.")
    part = types.Part.from_bytes(data=data, mime_type=mime)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=AuctionSheet,
        temperature=0,
    )
    text = call_gemini([part, "Extract all the data from this auction sheet."], config)
    try:
        return clean(AuctionSheet.model_validate_json(text))
    except ValidationError as e:
        raise ExtractionError("The model returned data in an unexpected shape. Please try again.") from e


def extract_sheet(path: Path) -> AuctionSheet:
    mime, _ = mimetypes.guess_type(path.name)
    return extract_sheet_bytes(path.read_bytes(), mime or "")


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

KEY_FIELDS = ["make", "model", "model_year", "mileage_km", "overall_grade",
              "interior_grade", "exterior_grade", "inspector_notes_english", "starting_price"]


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python auction_extract.py path/to/sheet.(jpg|png|webp|pdf)")
        sys.exit(1)
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)
    try:
        sheet = extract_sheet(path)
    except ExtractionError as e:
        print(f"Error: {e}")
        sys.exit(1)

    out = json.dumps(sheet.model_dump(), indent=2, ensure_ascii=False)
    print(out)
    out_path = path.with_suffix(".extracted.json")
    out_path.write_text(out, encoding="utf-8")
    print(f"\nSaved to {out_path}")

    data = sheet.model_dump()
    filled = [f for f in KEY_FIELDS if data.get(f) not in (None, "", [])]
    print(f"Key fields filled: {len(filled)}/{len(KEY_FIELDS)} | Damage marks: {len(sheet.damage_marks)}")
    if sheet.uncertain_fields:
        print("Model flagged as uncertain:", ", ".join(sheet.uncertain_fields))


if __name__ == "__main__":
    main()
