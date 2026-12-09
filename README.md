# Student Response Lab

Student Response Lab studies what NLP models can learn from student explanations, how much question wording and selected answers contribute, and when predictions should go to an instructor for review. The research compares four educational benchmarks. The browser prototype uses the MAP model to suggest one of three explanation labels: **Correct**, **Misconception**, or **Neither**.

- [Project showcase](showcase/index.html) · Research questions, datasets, experiments, and prototype interface
- [Phase 2 notebook](nlp_phase2_extended_allrun_filled%20%281%29.ipynb) · Data preparation, splits, experiments, and discussion
- [Phase 3 metrics](prototype/metrics.json) · Model settings, test counts, and review outcomes

## Key results

| Benchmark | What the model predicts | Main result |
| --- | --- | --- |
| **MAP** | Three-way explanation status | The lexical model scored **0.839 macro-F1** with all inputs on familiar questions, **0.790** with the explanation alone, and **0.657** with the question and selected option alone. On whole held-out questions, all-input macro-F1 fell to **0.425** in Phase 2. |
| **SemEval** | Five-way short-answer label | On SciEntsBank unseen domains, fine-tuning improved macro-F1 from **0.274** for the lexical model to **0.374**. |
| **Eedi** | Ranked misconception descriptions | With the question and incorrect option, fine-tuned MiniLM scored **0.236 MAP@25** against **0.099** for TF-IDF. |
| **MathDial** | Ranked descriptions of learner confusion | With candidates from the same problem, fine-tuned MiniLM scored **0.570 MRR** against **0.566** for random ranking. |

**Macro-F1** averages per-label F1 equally. **MAP@25** rewards an early target rank and gives zero credit outside the top 25. **MRR** averages the reciprocal rank of the recorded target. Each metric applies to its own task and evaluation set.

### What the prototype does

The saved TF-IDF + linear SVM auto-labels a response when the question is familiar, the explanation is present, and confidence meets the validation cutoff (about **0.716**). Unfamiliar questions, blank explanations, and lower-confidence responses go to instructor review. An unfamiliar question can still receive a tentative label.

| Familiar-question test measure | Result |
| --- | --- |
| Coverage | **78.0%** — 4,287 automatic labels out of 5,494 responses |
| Accepted accuracy | **90.5%** — 3,880 expert matches out of 4,287 automatic labels |
| Overall accuracy before review | **84.5%** — 4,644 expert matches out of 5,494 proposed labels |
| Sent for instructor review | **1,207** responses |

See the [per-question test summary](prototype/report_test_summary.csv) and [coverage versus accepted-accuracy figure](prototype/risk_coverage.png). The unfamiliar-question drop motivates the review rule. The MAP benchmark covers 15 questions, and agreement is measured against benchmark annotations.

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

### 3. Train and start the showcase

From the repository root with the environment active:

```sh
python build_proto.py
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=student-response-lab --ExecutePreprocessor.timeout=900 prototype/misra_prototype.ipynb
python -m showcase.serve
```

The first command generates the Phase 3 notebook. Executing it creates the model bundle `prototype/misra_diag_model.joblib`, prediction reports, metrics, and the coverage figure. Run `python showcase/pack.py` before starting the server if you also want to populate the saved evaluation examples in the showcase.

### 4. Score a response or CSV

1. Open [the local Prototype page](http://127.0.0.1:8765/#prototype).
2. For a single response, use the form to enter the question, selected answer, and explanation.
3. For the batch walkthrough, click **Upload CSV → Use sample CSV → Score CSV**. One row from a familiar question should receive an automatic label. The unfamiliar hexagon question should go to instructor review.
4. Click **Download scored CSV** to save the predicted labels, decisions, and review reasons.

For your own UTF-8 CSV, use the header `question,answer,explanation`. The page accepts up to 5,000 responses and a 2 MB request. A missing-model error at startup means the notebook needs to finish generating the bundle. If port 8765 is busy, start the server with `python -m showcase.serve --port 8766` and open the same page on port 8766.

To browse the research and aggregate results without installing anything, open `showcase/index.html` from a local checkout. Live scoring requires the local server and generated artifacts. Raw datasets, model bundles, and row-level prediction exports are generated or obtained locally.
