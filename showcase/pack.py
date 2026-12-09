"""Build the showcase data script from the completed local notebook run."""

import csv
import json
from pathlib import Path


SHOWCASE = Path(__file__).resolve().parent
OUTPUTS = SHOWCASE.parent / "prototype"


def read_csv(name):
    with (OUTPUTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_demo(mode):
    labels = {row["row_id"]: row["status"] for row in read_csv(f"demo_labels_{mode}_questions.csv")}
    predictions = read_csv(f"report_{mode}_questions_predictions.csv")
    return [{**row, "expert": labels[row["id"]]} for row in predictions]


if __name__ == "__main__":
    payload = {
        "metrics": json.loads((OUTPUTS / "metrics.json").read_text(encoding="utf-8")),
        "demos": {mode: load_demo(mode) for mode in ("known", "new")},
    }
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    path = SHOWCASE / "evaluation.js"
    path.write_text("globalThis.MISRA_EVALUATION = " + data + ";\n", encoding="utf-8")
    print(path)
