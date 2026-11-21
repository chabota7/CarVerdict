"""
Report step: Gemini turns the extracted data + rule flags into plain-language advice.
The risk level comes from rules.py (deterministic). The AI only writes the explanation,
and is told to use nothing except the data it is given.
"""

import json
from typing import List

from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from auction_extract import AuctionSheet, ExtractionError, call_gemini
from rules import Flag, overall_risk


class Report(BaseModel):
    summary: str = Field(..., description="2-3 plain sentences: what the car is and the overall picture.")
    top_concerns: List[str] = Field(..., description="Up to 4 main concerns, most important first, each one sentence.")
    negotiation_points: List[str] = Field(..., description="Up to 4 points a buyer can use to negotiate, based only on the findings.")
    questions_for_seller: List[str] = Field(..., description="Up to 5 questions to ask the seller or auction.")
    verify_in_person: List[str] = Field(..., description="Up to 4 things to physically check or have a mechanic check.")


SYSTEM_PROMPT = """You write a short, clear used-car report for an ordinary buyer, based on an auction sheet.

Rules:
- Use ONLY the vehicle data and checks provided. Do not invent facts, prices, repair costs or market values.
- Do not state anything about the car that is not in the data. If something is unknown, say it is unknown.
- Use plain language. Explain any technical term in a few words.
- The overall risk level is already decided. Do not change it. Explain it.
- You are not a mechanic or a lawyer. Do not promise the car is safe or a good deal.
- Keep every list item to one or two sentences."""


def generate_report(sheet: AuctionSheet, flags: List[Flag]) -> Report:
    payload = {
        "overall_risk": overall_risk(flags),
        "vehicle": sheet.model_dump(),
        "checks": [f.to_dict() for f in flags],
    }
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=Report,
        temperature=0.3,
    )
    text = call_gemini([json.dumps(payload, ensure_ascii=False)], config)
    try:
        return Report.model_validate_json(text)
    except ValidationError as e:
        raise ExtractionError("The report came back in an unexpected shape. Please try again.") from e
