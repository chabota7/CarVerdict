"""
Debug step: ask Gemini to simply read the sheet out loud (no schema, no JSON).

Run in the same terminal as before (key already set):
    python debug_read.py sheet.jpg

If this prints a good transcription, the image is fine and the problem is our prompt/schema.
If this prints little or nonsense, the problem is the image (too small, blurry, wrong crop).
"""

import mimetypes
import os
import sys
from pathlib import Path

from google import genai
from google.genai import types

MODEL = os.environ.get("MODEL", "gemini-3.5-flash")  # this one worked for you


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python debug_read.py sheet.jpg")
        sys.exit(1)

    path = Path(sys.argv[1])
    mime, _ = mimetypes.guess_type(path.name)
    print(f"File: {path.name} | type: {mime} | size: {path.stat().st_size / 1024:.0f} KB")

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY in this terminal first.")

    client = genai.Client(api_key=api_key)
    part = types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)

    prompt = (
        "This should be a used-car auction sheet. Do the following:\n"
        "1. In one sentence, say what this image actually is.\n"
        "2. Transcribe ALL the text you can read, in the original language, line by line.\n"
        "3. Then give an English translation of what you transcribed.\n"
        "4. List anything you could not read."
    )

    response = client.models.generate_content(model=MODEL, contents=[part, prompt])
    print(f"\nModel: {MODEL}\n")
    print(response.text)


if __name__ == "__main__":
    main()
