"""
Deterministic checks on the extracted sheet. No AI here: plain Python rules, so every
flag can be explained and tested. The AI only writes the report text afterwards.

IMPORTANT: damage-code meanings vary a little between auction houses. This is a
simplified legend. Show the user that it is a guide and not an official reading.
"""

import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Dict, List

from auction_extract import AuctionSheet

# letter -> (meaning, kind)
DAMAGE_TYPES = {
    "A": ("scratch", "cosmetic"),
    "U": ("dent", "cosmetic"),
    "B": ("dent with scratch", "cosmetic"),
    "W": ("wavy surface (possible repair)", "repair"),
    "X": ("panel needs replacing", "repair"),
    "XX": ("panel replaced", "repair"),
    "Y": ("crack", "damage"),
    "S": ("rust", "corrosion"),
    "C": ("corrosion", "corrosion"),
}
SIZES = {"1": "small", "2": "medium", "3": "large"}
LEVEL_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}


@dataclass
class Flag:
    level: str  # high | medium | low | info
    title: str
    detail: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def decode_code(code: str) -> List[dict]:
    """'A3' -> one mark. 'A3U1' -> two marks. 'AU2' -> A2 and U2. Unknown letters are skipped."""
    marks = []
    for letters, num in re.findall(r"([A-Z]+)(\d?)", (code or "").upper()):
        parts = [letters] if letters in DAMAGE_TYPES else list(letters)
        for p in parts:
            if p in DAMAGE_TYPES:
                meaning, kind = DAMAGE_TYPES[p]
                marks.append({"letter": p, "meaning": meaning, "kind": kind, "size": SIZES.get(num)})
    return marks


def _marks_by_kind(sheet: AuctionSheet) -> Dict[str, list]:
    by_kind: Dict[str, list] = {"cosmetic": [], "repair": [], "damage": [], "corrosion": []}
    for mark in sheet.damage_marks:
        for m in decode_code(mark.code or ""):
            by_kind[m["kind"]].append((mark.location or "unknown area", m))
    return by_kind


def check_repairs(sheet: AuctionSheet, by_kind) -> List[Flag]:
    flags = []
    grade = (sheet.overall_grade or "").strip().upper()
    if grade in {"R", "RA"} or sheet.repair_noted_on_sheet is True:
        flags.append(Flag("high", "Repair history indicated",
                          "The sheet's grade or notes indicate the car has been repaired after an accident."))
    if by_kind["repair"]:
        places = ", ".join(sorted({f"{loc} ({m['meaning']})" for loc, m in by_kind["repair"]}))
        flags.append(Flag("high", "Possible repair or panel replacement", f"Repair-type marks at: {places}."))
    if by_kind["damage"]:
        places = ", ".join(sorted({f"{loc} ({m['meaning']})" for loc, m in by_kind["damage"]}))
        flags.append(Flag("medium", "Cracks marked", f"Crack marks at: {places}."))
    if not flags and sheet.repair_noted_on_sheet is None:
        flags.append(Flag("info", "Repair history not stated",
                          "No repair marks were found, but the sheet does not explicitly say there is no repair history. "
                          "Absence of marks is not proof, so confirm with the auction or seller."))
    return flags


def check_corrosion(sheet: AuctionSheet, by_kind) -> List[Flag]:
    notes = (sheet.inspector_notes_english or "") + " " + (sheet.inspector_notes_original or "")
    in_notes = bool(re.search(r"rust|corrosion", notes, re.I))
    count = len(by_kind["corrosion"])
    if not in_notes and count == 0:
        return []
    many = bool(re.search(r"many|severe|heavy|extensive", notes, re.I))
    level = "high" if (many or count >= 3) else "medium"
    bits = []
    if count:
        bits.append(f"{count} corrosion/rust mark(s) on the diagram")
    if in_notes:
        bits.append("rust or corrosion mentioned in the inspector's notes")
    return [Flag(level, "Rust / corrosion", "; ".join(bits).capitalize() + ". Check the underbody and structural areas in person.")]


def check_cosmetics(sheet: AuctionSheet, by_kind) -> List[Flag]:
    marks = by_kind["cosmetic"]
    large = [m for _, m in marks if m["size"] == "large"]
    if len(large) >= 4:
        return [Flag("medium", "Many large cosmetic marks",
                     f"{len(large)} large scratch/dent marks out of {len(marks)} cosmetic marks. "
                     "Cosmetic only, but a fair basis for negotiating the price.")]
    if len(marks) >= 6:
        return [Flag("low", "Many small cosmetic marks", f"{len(marks)} scratch/dent marks in total.")]
    return []


def check_mileage(sheet: AuctionSheet) -> List[Flag]:
    if not sheet.mileage_km or not sheet.model_year:
        return []
    age = max(date.today().year - sheet.model_year, 1)
    per_year = sheet.mileage_km / age
    if age >= 4 and per_year < 3000:
        return [Flag("medium", "Unusually low mileage for its age",
                     f"About {per_year:,.0f} km per year over {age} years. Very low readings can be a sign of odometer "
                     "tampering, so ask for service records or the auction's mileage verification.")]
    if per_year > 20000:
        return [Flag("medium", "High mileage for its age",
                     f"About {per_year:,.0f} km per year over {age} years, so expect more wear than the year suggests.")]
    return [Flag("info", "Mileage looks plausible",
                 f"About {per_year:,.0f} km per year over {age} years, which is within a normal range.")]


def check_grades(sheet: AuctionSheet) -> List[Flag]:
    flags = []
    grade = (sheet.overall_grade or "").strip().upper()
    try:
        value = float(grade)
        if value <= 2:
            flags.append(Flag("high", "Poor overall grade", f"Overall grade {grade} is well below average."))
        elif value <= 3:
            flags.append(Flag("medium", "Below-average overall grade", f"Overall grade {grade} is below average."))
        elif value <= 3.5:
            flags.append(Flag("info", "Average overall grade", f"Overall grade {grade} is average for a used car."))
    except ValueError:
        pass
    interior = (sheet.interior_grade or "").strip().upper()
    if interior in {"D", "E"}:
        flags.append(Flag("medium", "Poor interior grade", f"Interior grade {interior} indicates heavy wear."))
    elif interior == "C":
        flags.append(Flag("low", "Interior wear", "Interior grade C indicates noticeable wear."))
    return flags


def check_data_gaps(sheet: AuctionSheet) -> List[Flag]:
    flags = []
    labels = {"make": "make", "model": "model", "model_year": "year", "mileage_km": "mileage", "overall_grade": "overall grade"}
    missing = [label for field, label in labels.items() if getattr(sheet, field) in (None, "")]
    if missing:
        flags.append(Flag("low", "Some details could not be read", f"Not read from the sheet: {', '.join(missing)}. Verify these manually."))
    if sheet.uncertain_fields:
        flags.append(Flag("low", "Low-confidence readings",
                          f"The reader was unsure about: {', '.join(sheet.uncertain_fields)}. Compare these with the original sheet."))
    return flags


def run_checks(sheet: AuctionSheet) -> List[Flag]:
    by_kind = _marks_by_kind(sheet)
    flags = (check_repairs(sheet, by_kind) + check_corrosion(sheet, by_kind) + check_cosmetics(sheet, by_kind)
             + check_mileage(sheet) + check_grades(sheet) + check_data_gaps(sheet))
    return sorted(flags, key=lambda f: LEVEL_ORDER[f.level])


def overall_risk(flags: List[Flag]) -> str:
    levels = {f.level for f in flags}
    if "high" in levels:
        return "High"
    if "medium" in levels:
        return "Medium"
    return "Low"
