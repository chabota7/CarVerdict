# CarVerdict

**Upload a used-car auction sheet. Get a plain-language check of its risks and what to ask before you buy.**

- Live demo: https://carverdict.streamlit.app/
- Demo video: [PASTE YOUR VIDEO URL]
- Built for SLAY HACKS 2026

## The problem

A used-car auction sheet packs a car's condition into small grades, codes and diagram marks. Most buyers cannot read them, and a missed repair mark, rust note or odd mileage can cost thousands. Translation alone does not tell a buyer what matters, what to negotiate on, or what to ask the seller.

## What CarVerdict does

1. **Reads the sheet.** Upload a JPG, PNG, WebP or PDF. Gemini's vision model extracts the details (make, model, year, mileage, grades, damage marks, inspector notes, equipment) into a strict, validated JSON structure.
2. **Runs rule-based checks.** Plain Python rules decode the damage codes and flag repair marks, rust and corrosion, many large cosmetic marks, unusual mileage for the car's age, and poor grades. No AI is involved in this step, so every flag can be explained and tested.
3. **Writes a buyer's report.** Gemini turns the extracted data and the rule flags into a short report: a summary, main concerns, negotiation points, questions for the seller, and things to check in person. The overall risk level (Low, Medium, High) is set by the rules, not by the AI.
4. **Shows its work.** The original sheet is displayed beside the extracted values so the user can check them.

A "Load sample" button in the sidebar opens a saved example instantly, so the app can be tried without uploading anything.

## How AI is used (and where it is not)

| Step | Method |
| --- | --- |
| Reading the sheet | Gemini vision, forced to return JSON that matches a Pydantic schema; unreadable fields must be `null`, and the model lists fields it is unsure about |
| Harder sheets | If the first read fills too few key fields, a second mode enlarges the sheet into overlapping crops, asks Gemini to transcribe the text first, then structures the transcript |
| Risk checks | Deterministic Python rules (`rules.py`), no AI |
| Risk level | Decided by the rules |
| Report text | Gemini, told to use only the extracted data and the rule flags, and not to invent facts, prices or repair costs |

## Responsible use

- Uploaded sheets are processed in memory and are not saved by the app. They are sent to the Gemini API for processing, so users should not upload sheets that contain personal information.
- Chassis numbers and VINs are deliberately not extracted.
- Fields the model cannot read stay empty instead of being guessed, and low-confidence readings are flagged.
- Every report carries a disclaimer: it is informational, not a mechanical inspection or professional advice.
- The damage-code legend is a simplified guide and can differ between auction houses. The app says so.

## Known limitations

- Works best with clear, high-resolution, English-language sheets. **Japanese sheets are experimental:** dense layouts and small print are often not read reliably, so values must be checked against the original.
- Accuracy has been tested on a small number of sheets, not on a large benchmark.
- The AI can misread digits or codes. Always compare the extracted values with the original sheet shown beside them.
- Runs on a free-tier API key, so heavy use may hit rate limits.

## Run it locally

```
git clone [PASTE YOUR REPO URL]
cd CarVerdict
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell. On Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Get a free Gemini API key at https://aistudio.google.com/apikey and set it:

```
$env:GEMINI_API_KEY="your-key"      # Windows PowerShell. On Mac/Linux: export GEMINI_API_KEY="your-key"
python -m streamlit run app.py
```

To try it without a key, use the sample button: it loads saved results from the `samples` folder.

## Deploy

Deploy `app.py` on Streamlit Community Cloud and add this in the app's Secrets settings:

```
GEMINI_API_KEY = "your-key"
```

## Project structure

- `app.py`: Streamlit interface
- `auction_extract.py`: sheet reading with Gemini, schema, fallback mode
- `rules.py`: deterministic checks and damage-code decoding
- `report.py`: buyer's report generation
- `samples/`: sample sheet with saved extraction and report
- `requirements.txt`: dependencies

## Built with

Python, Streamlit, Google Gemini API (google-genai), Pydantic, Pillow.
