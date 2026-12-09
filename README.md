# Student Response Lab

This educational NLP project compares models on MAP written explanations, SemEval short answers, Eedi misconception retrieval, and MathDial tutoring dialogue. Start with [the showcase](showcase/index.html) or the annotated Phase 2 notebook.

The MAP lexical model reached 0.839 macro-F1 on held-out responses to familiar questions and about 0.425 on whole unfamiliar questions. The prototype automatically labeled 78.0% of familiar test responses with 90.5% agreement among the accepted labels. It sends unfamiliar questions to instructor review. See [evaluation metrics](prototype/metrics.json).

## Running locally

- Open the showcase HTML in your browser to read the research, datasets, and aggregate results.
- Obtain data from the benchmark providers linked in the showcase. For the MAP prototype, put the official labeled MAP release at data/map/train.csv and the Phase 2 split at outputs/splits/map_splits.csv. Generate split assignments with the Phase 2 notebook if you do not already have them.
- Run python build_proto.py to generate the prototype notebook, then execute it to train and export the model and demo records. Run python showcase/pack.py to populate the saved examples.
- With Flask and the model dependencies installed, run python -m showcase.serve and open http://127.0.0.1:8765/.

Raw datasets, model weights, row-level prediction exports, and cached notebook output are kept local. The public notebook retains the implementation, presenter notes, and written findings. The public showcase includes aggregate metrics and a small number of annotated examples for explaining the dataset schema.
