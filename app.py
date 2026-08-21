"""
AgriVision backend
-------------------
A small Flask API with ONE important job:

    1. Receive a crop photo from the browser (camera or file upload)
    2. Send it to Google Gemini (multimodal vision model) with a carefully
       written prompt asking for disease diagnosis + yield impact
    3. Force Gemini to answer in strict JSON (using a response schema)
    4. Send that JSON straight back to the frontend, which draws the charts

Run it with:
    python app.py
"""

import os
import json
import traceback

from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. Setup
# ---------------------------------------------------------------------------

load_dotenv()  # reads the .env file so os.environ can see GEMINI_API_KEY

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Copy .env.example to .env and paste your "
        "key from https://aistudio.google.com/app/apikey into it."
    )

# NOTE ON MODEL NAME: Google renames/retires models over time.
# "gemini-2.5-flash" is stable and multimodal (text + vision) as of writing.
# If you get a 404 "model not found" error, check the current list at
# https://ai.google.dev/gemini-api/docs/models and swap the string below.
MODEL_NAME = "gemini-2.5-flash"

client = genai.Client(api_key=API_KEY)

app = Flask(__name__)
CORS(app)  # allow the frontend (running on a different port/file) to call this API

MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB safety limit

# ---------------------------------------------------------------------------
# 2. The prompt — this is the real "brain" of the app.
#    We ask Gemini to behave like an agronomist AND to only ever answer
#    in JSON that matches our schema, so the frontend never has to guess.
# ---------------------------------------------------------------------------

SYSTEM_INSTRUCTION = """You are AgriVision, an expert agricultural pathologist and
agronomist assistant. A farmer has uploaded a photo of a crop leaf/plant taken with
a phone camera in a real field (lighting may be imperfect).

Your job:
1. Identify the crop if possible.
2. Decide whether the plant shows signs of disease, pest damage, or nutrient
   deficiency, and name the most likely condition(s).
3. Explain WHY you think that (visible symptoms: spots, discoloration, wilting,
   lesions, mold, curling, etc.)
4. Give clear, practical, low-cost prevention / treatment steps a smallholder
   farmer can actually do.
5. Project how the crop's health / relative yield potential would trend over
   the next several weeks in TWO scenarios: (a) if nothing is done about the
   detected issue, and (b) if the recommended prevention steps are followed
   promptly. Express yield as a percentage of the healthy maximum (0-100).
   These are educational estimates for a hackathon demo, not lab-grade
   predictions — keep them agronomically reasonable and clearly monotonic.
6. If the plant looks healthy, disease_detected must be false, severity
   "None", and the yield projection should show a normal healthy growth
   curve in both arrays (they can be identical).

Always respond with ONLY valid JSON matching the provided schema. Do not
include markdown fences, commentary, or any text outside the JSON object.
"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "crop_name": {"type": "string"},
        "disease_detected": {"type": "boolean"},
        "disease_name": {"type": "string"},
        "confidence_percent": {"type": "integer"},
        "severity": {
            "type": "string",
            "enum": ["None", "Low", "Medium", "High", "Critical"],
        },
        "symptoms_observed": {"type": "array", "items": {"type": "string"}},
        "likely_causes": {"type": "array", "items": {"type": "string"}},
        "prevention_measures": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "step": {"type": "string"},
                    "detail": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "enum": ["High", "Medium", "Low"],
                    },
                },
                "required": ["step", "detail", "priority"],
            },
        },
        "yield_projection": {
            "type": "object",
            "properties": {
                "week_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "e.g. ['Week 0','Week 2','Week 4','Week 6','Week 8','Week 10']",
                },
                "yield_if_untreated_percent": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "yield_if_treated_percent": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
            },
            "required": [
                "week_labels",
                "yield_if_untreated_percent",
                "yield_if_treated_percent",
            ],
        },
        "summary": {"type": "string"},
    },
    "required": [
        "crop_name",
        "disease_detected",
        "disease_name",
        "confidence_percent",
        "severity",
        "symptoms_observed",
        "likely_causes",
        "prevention_measures",
        "yield_projection",
        "summary",
    ],
}


# ---------------------------------------------------------------------------
# 3. The route the frontend calls
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded under field name 'image'"}), 400

    file = request.files["image"]
    image_bytes = file.read()

    if not image_bytes:
        return jsonify({"error": "Uploaded image is empty"}), 400
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return jsonify({"error": "Image too large (max 8MB)"}), 400

    mime_type = file.mimetype or "image/jpeg"

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                "Analyze this crop photo and respond following your instructions.",
            ],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=RESPONSE_SCHEMA,
            ),
        )

        result = json.loads(response.text)
        return jsonify(result)

    except Exception as exc:  # noqa: BLE001 - we want to surface this to the demo UI
        traceback.print_exc()
        return jsonify({"error": f"Gemini analysis failed: {exc}"}), 500


if __name__ == "__main__":
    # debug=True auto-reloads while you edit app.py during development.
    # Turn it off before you demo/deploy.
    app.run(host="0.0.0.0", port=5000, debug=True)
