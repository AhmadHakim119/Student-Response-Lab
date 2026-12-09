"""Run the showcase and saved MAP classifier on this computer."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory
import joblib
import pandas as pd
from werkzeug.exceptions import RequestEntityTooLarge

from misra_inference import Diagnoser


SHOWCASE = Path(__file__).resolve().parent
ROOT = SHOWCASE.parent
OUTPUTS = ROOT / "prototype"
MODEL = OUTPUTS / "misra_diag_model.joblib"
MAX_ROWS = 5000
MAX_BYTES = 2 * 1024 * 1024
INPUTS = ("question", "answer", "explanation")
ASSETS = {"style.css", "evaluation.js", "showcase.js", "live.js"}
DOWNLOADS = {
    "misra_prototype.ipynb", "metrics.json", "report_test_summary.csv",
    "risk_coverage.png",
}
SOURCES = {
    "Diagnosing Student Understanding Across Educational Texts.pdf",
    "nlp_phase2_extended_allrun_filled (1).ipynb",
}
UNFAMILIAR = {
    "question": "What is the area of a regular hexagon with sides of length 4?",
    "answer": "24 square units",
    "explanation": "I multiplied six times four.",
}


def presentation_examples():
    with (OUTPUTS / "report_known_questions_predictions.csv").open(encoding="utf-8", newline="") as file:
        known = next(row for row in csv.DictReader(file) if row["decision"] == "Auto-labelled")
    return {
        "known": {**{key: known[key] for key in ("question", "explanation")}, "answer": known["selected_answer"]},
        "new": UNFAMILIAR,
    }


def read_upload(raw):
    if b"\x00" in raw:
        raise ValueError("Choose a UTF-8 CSV file.")
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    headers = next(reader, [])
    normalized = [name.strip().lower().replace(" ", "_") for name in headers]
    if not headers or not all(normalized) or len(normalized) != len(set(normalized)):
        raise ValueError("The CSV needs a header row with unique, nonempty column names.")
    rows = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(headers):
            raise ValueError(f"CSV line {reader.line_num} does not match the header column count.")
        rows.append(row)
        if len(rows) > MAX_ROWS:
            raise ValueError(f"Upload {MAX_ROWS:,} responses or fewer at a time.")
    if not rows:
        raise ValueError("The CSV has no responses beneath its header.")
    return pd.DataFrame(rows, columns=headers)


def create_app():
    app = Flask(__name__, static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=MAX_BYTES, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    if not MODEL.is_file():
        raise FileNotFoundError(f"Saved MAP model missing: {MODEL}")
    classifier = Diagnoser(joblib.load(MODEL))

    @app.get("/")
    @app.get("/showcase/")
    def index():
        return send_from_directory(SHOWCASE, "index.html")

    @app.get("/<name>")
    @app.get("/showcase/<name>")
    def asset(name):
        if name in ASSETS:
            return send_from_directory(SHOWCASE, name)
        if name in SOURCES:
            return send_from_directory(ROOT, name)
        return "", 404

    @app.get("/prototype/<name>")
    def download(name):
        if name in DOWNLOADS:
            return send_from_directory(OUTPUTS, name, as_attachment=True)
        return "", 404

    @app.get("/api/status")
    def status():
        return jsonify(model="TF-IDF + linear SVM", familiar_questions=len(classifier.b["known"]))

    @app.get("/api/examples")
    def examples():
        return jsonify(presentation_examples())

    @app.get("/api/sample.csv")
    def sample():
        output = StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=INPUTS)
        writer.writeheader()
        writer.writerows(presentation_examples().values())
        return Response(output.getvalue(), mimetype="text/csv", headers={
            "Content-Disposition": 'attachment; filename="misra-sample.csv"',
        })

    @app.post("/api/score")
    def score():
        if request.is_json:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict) or any(not isinstance(payload.get(key), str) for key in INPUTS):
                return jsonify(error="Provide a question, selected answer, and explanation as text."), 400
            frame = pd.DataFrame([{key: payload[key] for key in INPUTS}])
        elif request.mimetype == "text/csv":
            try:
                frame = read_upload(request.get_data())
            except UnicodeDecodeError:
                return jsonify(error="Save the file as CSV UTF-8 and upload it again."), 400
            except (ValueError, csv.Error) as error:
                return jsonify(error=str(error)), 400
        else:
            return jsonify(error="Choose a CSV file or use the single-response form."), 415

        try:
            predictions = classifier.predict(frame)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        accepted = int(predictions.decision.eq("Auto-labelled").sum())
        return jsonify(
            rows=json.loads(predictions.to_json(orient="records", force_ascii=False)),
            auto_labelled=accepted,
            sent_to_review=len(predictions) - accepted,
        )

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error="This submission exceeds 2 MB. Split it into smaller CSV files."), 413

    @app.after_request
    def local_response(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    create_app().run(host="127.0.0.1", port=args.port)
