# Student Response Lab

A local prototype for reviewing written math explanations from the MAP dataset. Enter a single response or upload a CSV. The model suggests **Correct**, **Misconception**, or **Neither** and applies a review rule. Unfamiliar questions, blank explanations, and lower-confidence responses go to instructor review.

- [Phase 2 notebook](nlp_phase2_extended_allrun_filled%20%281%29.ipynb) · Data preparation, split generation, and experiment records
- [Phase 3 evaluation metrics](prototype/metrics.json) · Model settings and test results

## Run the demo locally

### 1. Clone and install

Use Python 3.11 or 3.12. Run these commands from a terminal:

```sh
git clone https://github.com/AhmadHakim119/Student-Response-Lab.git
cd Student-Response-Lab
python -m venv .venv
```

Activate the environment using `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install the CPU demo dependencies:

```sh
python -m pip install "Flask>=3.1,<4" joblib numpy pandas scipy scikit-learn matplotlib nbconvert ipykernel
python -m ipykernel install --sys-prefix --name student-response-lab
```

### 2. Prepare the MAP data and split

Place the [official labeled MAP training CSV](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/data) at `data/map/train.csv`. Put the saved Phase 2 split at `outputs/splits/map_splits.csv`. Keep the original CSV row order so its rows match the split assignments.

If you need to regenerate that split, use the data-loading, preprocessing, and split sections of the [Phase 2 notebook](nlp_phase2_extended_allrun_filled%20%281%29.ipynb). Follow the notebook’s dataset setup and set the `NLP_ROOT` environment variable to the absolute checkout path for a local run. The split cell writes `outputs/splits/map_splits.csv`. You can stop after generating the splits for the demo.

### 3. Train and start the prototype

From the repository root with the environment active:

```sh
python build_proto.py
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=student-response-lab --ExecutePreprocessor.timeout=900 prototype/misra_prototype.ipynb
python -m showcase.serve
```

The first command generates the Phase 3 notebook. Executing it creates the model bundle `prototype/misra_diag_model.joblib`, prediction reports, metrics, and the coverage figure.

### 4. Score a response or CSV

1. Open [the local Prototype page](http://127.0.0.1:8765/#prototype).
2. For a single response, use the form to enter the question, selected answer, and explanation.
3. For the batch walkthrough, click **Upload CSV → Use sample CSV → Score CSV**. One row from a familiar question should receive an automatic label. The unfamiliar hexagon question should go to instructor review.
4. Click **Download scored CSV** to save the predicted labels, decisions, and review reasons.

For your own UTF-8 CSV, use the header `question,answer,explanation`. The page accepts up to 5,000 responses and a 2 MB request. A missing-model error at startup means the notebook needs to finish generating the bundle. If port 8765 is busy, start the server with `python -m showcase.serve --port 8766` and open the same page on port 8766.

Live scoring requires the local server and generated model. Keep the notebook’s model bundle and prediction reports in `prototype/` so the built-in examples and sample CSV work. Raw datasets, model bundles, and row-level prediction exports are generated or obtained locally.
