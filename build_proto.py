import argparse
import ast
import json
import uuid
from pathlib import Path
CELLS = []
def md(t): CELLS.append(('markdown', t.strip('\n')))
def code(t): CELLS.append(('code', t.strip('\n')))

md("""
# MISRA-EDU · Phase 3: Prototype
**An instructor-reviewed diagnostic report for student explanations** · Ahmad Hakim

This prototype implements the design in Section 9 of the proposal: a tool that takes student explanations, labels the ones it is confident about, hands the rest back to the instructor, and never changes a grade.

**What it does**
1. Reads a CSV with a question, the selected answer and the student's written explanation.
2. Predicts the explanation status (Correct, Misconception or Neither) with a keyword model, the method Phase 2 found to be within about 0.01-0.02 macro-F1 of the fine-tuned models while running on a CPU.
3. Attaches a calibrated confidence and labels an explanation automatically only when it is above a threshold chosen on validation data to reach a target accuracy.
4. Detects questions it was never tested on and hands those back to the instructor, because Phase 2 showed scores roughly halve on new questions.
5. Produces a per-question report with example explanations and the words that drove each prediction.

**How to run (CPU):** Set `NLP_ROOT` to the Phase 2 folder or open this notebook inside that folder. Run the cells in order with the original `data/map/train.csv` and `outputs/splits/map_splits.csv`. Outputs go to `prototype/`. The final cell starts the optional local interface when `MISRA_LAUNCH_UI=1`.

| Section | What |
|---|---|
| 0-1 | Setup, data, the same split as Phase 2 |
| 2 | Train and save the keyword model |
| 3 | Confidence and the "send to the instructor" rule |
| 4 | New questions: how much to trust the tool |
| 5 | The diagnostic tool (code) |
| 6-8 | Demo inputs; demo on known questions; demo on new questions |
| 9 | Where it fails |
| 10 | One explanation at a time |
| 11 | Results summary and limitations |
| 12 | Optional local interface |
""")

md("## 0. Setup")
code("""
import os, sys, json, time, hashlib, platform
from pathlib import Path
import numpy as np, pandas as pd
import joblib, sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt
try:
    from IPython.display import display, Markdown
except ImportError:
    if 'display' not in globals():
        display, Markdown = print, str
pd.set_option('display.width', 200, 'display.max_columns', 30, 'display.max_colwidth', 90)

if 'google.colab' in sys.modules and 'NLP_ROOT' not in os.environ:
    from google.colab import drive
    drive.mount('/content/drive')
default_root = '/content/drive/MyDrive/nlp_phase2' if 'google.colab' in sys.modules else next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'data' / 'map').is_dir()), Path.cwd())
ROOT = Path(os.environ.get('NLP_ROOT', default_root)).expanduser().resolve()
DATA, P2, OUT = ROOT / 'data', ROOT / 'outputs', ROOT / 'prototype'
OUT.mkdir(parents=True, exist_ok=True)

CFG = dict(seed=42, C_grid=[0.1, 1.0], cw_power=0.5, target_acc=0.90, min_cov=0.05, demo_n=300, demo_unfamiliar_fold=0)
NAMES = ['Correct', 'Misconception', 'Neither']
print('ROOT:', ROOT)
""")

code(Path(__file__).with_name("misra_inference.py").read_text(encoding="utf-8"))

md("""
## 1. Data
The prototype uses MAP (`train.csv`): each row is one student's explanation to one of 15 maths questions, with expert labels. The tool is given only the question, the selected answer and the explanation. The labels are used for training and for checking the tool, never as an input.

The same 70/15/15 split as Phase 2 is reused (read from `map_splits.csv`), so the model is trained on the training part only and the test part stays untouched until Section 7.
""")
code("""
src = DATA / 'map' / 'train.csv'
sf = P2 / 'splits' / 'map_splits.csv'
for path in (src, sf):
    if not path.is_file():
        raise FileNotFoundError(f'Required Phase 2 input missing: {path}. Set NLP_ROOT to the Phase 2 folder.')
DATA_HASH = hashlib.sha256(src.read_bytes()).hexdigest()
SPLIT_HASH = hashlib.sha256(sf.read_bytes()).hexdigest()
hash_manifest = P2 / 'data_hashes.json'
if hash_manifest.is_file():
    expected_hash = json.loads(hash_manifest.read_text(encoding='utf-8'))['map/train.csv']
    if DATA_HASH != expected_hash:
        raise ValueError(f'{src} does not match the Phase 2 data hash.')
M = pd.read_csv(src, keep_default_na=False)

M['t_expl'] = M.StudentExplanation.map(norm_text)
M['t_q'] = M.QuestionText.map(norm_text)
M['t_ans'] = M.MC_Answer.map(norm_text)

splits = pd.read_csv(sf, usecols=['row_id', 'split_main', 'uq_fold'])
M = M.merge(splits, on='row_id', how='outer', validate='one_to_one', indicator=True)
if not M.pop('_merge').eq('both').all():
    raise ValueError('MAP data and split file do not contain the same row IDs.')
if M.split_main.value_counts().to_dict() != {'train': 25705, 'val': 5497, 'test': 5494}:
    raise ValueError('MAP partition counts differ from Phase 2.')
if (not M.uq_fold.isin(range(5)).all() or M.QuestionId.nunique() != 15
        or not M.groupby('QuestionId').uq_fold.nunique().eq(1).all()
        or not M.groupby('uq_fold').QuestionId.nunique().reindex(range(5)).eq(3).all()):
    raise ValueError('Expected five Phase 2 folds with three exclusive questions each.')
if not M.groupby(M.t_expl.str.lower()).split_main.nunique().eq(1).all():
    raise ValueError('A normalized explanation crosses Phase 2 main partitions.')
print('split loaded from Phase 2:', sf)
print('MAP SHA-256:', DATA_HASH, '| split SHA-256:', SPLIT_HASH)

M['txt'] = M.t_expl + ' [SEP] ' + M.t_q + ' ' + M.t_ans
M['status'] = M.Category.str.split('_').str[1]
M['y'] = M.status.map({n: i for i, n in enumerate(NAMES)})
assert M.y.notna().all(); M['y'] = M.y.astype(int)
M['qkey'] = M.t_q.str.lower()
tr, va, te = (M[M.split_main == s].reset_index(drop=True) for s in ('train', 'val', 'test'))
print(len(M), 'rows |', M.QuestionId.nunique(), 'questions | train', len(tr), 'val', len(va), 'test', len(te))
print(M.status.value_counts().to_dict())
""")

md("""
## 2. Train and save the keyword model
Word (1-2 grams) and character (2-5 grams) TF-IDF features feed a linear SVM, with the Phase 2 settings: class weights with power 0.5, and C chosen on validation macro-F1.
""")
code("""
def class_w(y, p=CFG['cw_power']):
    c = np.bincount(y, minlength=3)
    return {k: float((len(y) / (3 * c[k])) ** p) for k in range(3)}

def macro_f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, labels=np.unique(y), average='macro', zero_division=0))


def fit_model(trn, val=None):
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000, token_pattern=r'(?u)\\b\\w+\\b').fit(trn.txt)
    cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=150000).fit(trn.txt)
    u = trn.groupby(['txt', 'y']).size().reset_index(name='w')
    Xu, cw, best = featurize(wv, cv, u.txt), class_w(trn.y.values), None
    for C in (CFG['C_grid'] if val is not None else [1.0]):
        clf = LinearSVC(C=C, class_weight=cw, max_iter=300, tol=1e-3,
                        random_state=CFG['seed']).fit(Xu, u.y, sample_weight=u.w)
        f = macro_f1(val.y.values, clf.decision_function(featurize(wv, cv, val.txt)).argmax(1)) if val is not None else 0.0
        if best is None or f > best[0]: best = (f, C, clf)
    return dict(wv=wv, cv=cv, clf=best[2], C=best[1], val_f1=best[0])

t0 = time.time(); MAIN = fit_model(tr, va)
print(f'trained in {time.time() - t0:.0f}s | C = {MAIN["C"]} | validation macro-F1 {MAIN["val_f1"]:.3f}')
S_val = MAIN['clf'].decision_function(featurize(MAIN['wv'], MAIN['cv'], va.txt))
S_test = MAIN['clf'].decision_function(featurize(MAIN['wv'], MAIN['cv'], te.txt))
""")

md("""
## 3. Confidence and the "send to the instructor" rule
An SVM score is not a probability, so it is turned into one by dividing by a temperature `T` fitted on validation data (lowest log-loss). The tool labels an explanation automatically only when its confidence is at or above a threshold, chosen on validation data as the lowest threshold that keeps accuracy on the answered explanations at or above the target (0.90), while answering at least 5% of them. Everything else goes to the instructor. The test set is not used for any of these choices.
""")
code("""

def fit_temperature(S, y):
    grid = np.logspace(-1.5, 1.2, 80)
    nll = [-np.log(softmax(S, T)[np.arange(len(y)), y] + 1e-12).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])

def pick_threshold(conf, ok, target=CFG['target_acc'], min_cov=CFG['min_cov']):
    order = np.argsort(-conf); c = conf[order]; n = len(c)
    count = np.arange(1, n + 1)
    cum = np.cumsum(ok[order]) / count
    end_of_tie = np.r_[c[:-1] != c[1:], True]
    valid = end_of_tie & (cum >= target) & (count / n >= min_cov)
    return float(c[np.flatnonzero(valid).max()]) if valid.any() else None


def shown_rate(value):
    return 'unavailable' if pd.isna(value) else f'{value:.1%}'

def reliability(conf, ok, bins=(0, .5, .6, .7, .8, .9, 1.01)):
    b = pd.cut(conf, list(bins), right=False)
    return pd.DataFrame({'bin': b, 'conf': conf, 'ok': ok}).groupby('bin', observed=True).agg(n=('ok', 'size'), mean_confidence=('conf', 'mean'), accuracy=('ok', 'mean')).round(3)

T_F = fit_temperature(S_val, va.y.values)
P_val = softmax(S_val, T_F); ok_val = P_val.argmax(1) == va.y.values
THR_F = pick_threshold(P_val.max(1), ok_val)
threshold_text = 'none qualified' if THR_F is None else f'{THR_F:.3f}'
print(f'temperature {T_F:.3f} | threshold {threshold_text} (chosen on validation)')

P_test = softmax(S_test, T_F); conf_test = P_test.max(1); ok_test = P_test.argmax(1) == te.y.values
m = accepted_at(conf_test, THR_F)
accepted_accuracy = ok_test[m].mean() if m.any() else None
print(f'TEST: accuracy overall {ok_test.mean():.3f} | auto-labelled {m.mean():.1%} | accuracy among auto-labelled {shown_rate(accepted_accuracy)} | sent to instructor {1 - m.mean():.1%}')
print('Reliability on the test set (does a confidence of 0.9 mean about 90% right?)')
display(reliability(conf_test, ok_test))
""")

md("""
## 4. New questions: how much to trust the tool
Phase 2 showed that scores roughly halve on questions the model has never seen. The same five held-out-question folds are used here to measure what the confidence rule would do on new questions. For each fold a model is trained without three of the questions and predictions are made on those three. Pooling the five folds gives out-of-fold predictions for all 15 questions, as if each were new.
""")
code("""
FOLD = {}; oof = []
for f in range(5):
    te_f, tr_f = M[M.uq_fold == f], M[M.uq_fold != f]
    mod = fit_model(tr_f, None)
    FOLD[f] = dict(model=mod, known=set(tr_f.qkey))
    S = mod['clf'].decision_function(featurize(mod['wv'], mod['cv'], te_f.txt))
    oof.append(pd.DataFrame(S, columns=[0, 1, 2]).assign(y=te_f.y.values, fold=f))
    print('fold', f, 'done')
OOF = pd.concat(oof, ignore_index=True)
S_oof, y_oof = OOF[[0, 1, 2]].values, OOF.y.values
pred_oof = S_oof.argmax(1)
ACC_U, F1_U = float((pred_oof == y_oof).mean()), macro_f1(y_oof, pred_oof)
print(f'New-question tentative labels: accuracy {ACC_U:.3f}, macro-F1 {F1_U:.3f}. All rows require review.')

Pf = softmax(S_oof, T_F); cf = Pf.max(1); okf = Pf.argmax(1) == y_oof
mf = accepted_at(cf, THR_F)
new_counterfactual_accuracy = okf[mf].mean() if mf.any() else None
print(f'Applying the familiar-question cutoff to unfamiliar questions would accept {mf.mean():.1%} at {shown_rate(new_counterfactual_accuracy)} accuracy. This is a diagnostic comparison only.')
""")
code("""
def risk_coverage(conf, ok):
    o = np.argsort(-conf); return np.arange(1, len(o) + 1) / len(o), np.cumsum(ok[o]) / np.arange(1, len(o) + 1)

fig, ax = plt.subplots(figsize=(7, 4.2))
for lab, c, k in [('Familiar questions (test set)', conf_test, ok_test), ('Unfamiliar questions (familiar calibration)', cf, okf)]:
    x, y = risk_coverage(c, k); ax.plot(x, y, label=lab)
ax.axhline(CFG['target_acc'], color='grey', ls='--', lw=1); ax.set_xlabel('share of explanations auto-labelled'); ax.set_ylabel('accuracy on the auto-labelled ones')
ax.set_ylim(0.3, 1.0); ax.legend(loc='lower left'); ax.set_title('Accuracy vs share answered (dashed line = target)')
fig.tight_layout(); fig.savefig(OUT / 'risk_coverage.png', dpi=130); plt.show()
""")

md("""
The unfamiliar-question curve shows what would happen if the familiar-question calibration were applied there. The prototype sends every unfamiliar response to the instructor, with a tentative label and no confidence percentage.
""")

md("## 5. The diagnostic tool")
code("""


BANNER = ('**Read this first.** A predicted status is evidence about one written response, not proof of what the student understands. '
          'The tool never changes a grade. Explanations it is not confident about, and every explanation to a question it was not tested on, are sent to the instructor. '
          'The cue words show which words in the explanation pushed the prediction; they are model cues, not a validated explanation.')


def summarize(pred):
    g = []
    for q, d in pred.groupby('question', sort=False):
        a = d[d.decision == 'Auto-labelled']
        g.append({'question': q[:70] + ('...' if len(q) > 70 else ''), 'tested_on_this_question': bool(d.question_known.iloc[0]), 'explanations': len(d),
                  'auto_labelled': len(a), 'sent_to_instructor': len(d) - len(a), **{n: int((a.predicted_status == n).sum()) for n in NAMES}})
    return pd.DataFrame(g)

def examples(pred, n=2):
    rows = []
    for s in NAMES:
        a = pred[(pred.decision == 'Auto-labelled') & (pred.predicted_status == s)].sort_values('confidence', ascending=False).head(n)
        rows.append(a.assign(group=f'auto-labelled {s}'))
    rows.append(pred[pred.decision != 'Auto-labelled'].sort_values('confidence').head(n).assign(group='sent to instructor (least confident)'))
    return pd.concat(rows)[['group', 'predicted_status', 'confidence', 'explanation', 'cue_words']].reset_index(drop=True)
""")
code("""
BUNDLE = dict(wv=MAIN['wv'], cv=MAIN['cv'], clf=MAIN['clf'], names=NAMES, T_f=T_F, thr_f=THR_F, known=set(tr.qkey),
              meta=dict(trained_on='MAP train split', n_train=len(tr), C=MAIN['C'], target_accuracy=CFG['target_acc'], new_question_accuracy=ACC_U, new_question_macro_f1=F1_U,
                        data_sha256=DATA_HASH, split_sha256=SPLIT_HASH, sklearn=sklearn.__version__, python=platform.python_version(), saved=time.strftime('%Y-%m-%d')))
joblib.dump(BUNDLE, OUT / 'misra_diag_model.joblib')
TOOL = Diagnoser(joblib.load(OUT / 'misra_diag_model.joblib'))
chk = TOOL.predict(te.head(50), cues=False)
assert (chk.predicted_status.values == np.array(NAMES)[softmax(S_test[:50], T_F).argmax(1)]).all()
print('model saved and reloaded:', (OUT / 'misra_diag_model.joblib').name, f'({(OUT / "misra_diag_model.joblib").stat().st_size / 1e6:.1f} MB)')
""")

md("## 6. Demo inputs")
code("""
rs = np.random.RandomState(CFG['seed'])
dA = te.iloc[rs.choice(len(te), CFG['demo_n'], replace=False)]
f0 = CFG['demo_unfamiliar_fold']; pool = M[M.uq_fold == f0]
dB = pool.iloc[rs.choice(len(pool), CFG['demo_n'], replace=False)]
for tag, d in [('known', dA), ('new', dB)]:
    d[['row_id', 'QuestionText', 'MC_Answer', 'StudentExplanation']].to_csv(OUT / f'demo_students_{tag}_questions.csv', index=False)
    d[['row_id', 'status']].to_csv(OUT / f'demo_labels_{tag}_questions.csv', index=False)
print('demo A (known questions):', len(dA), 'rows from', dA.QuestionId.nunique(), 'questions')
print('demo B (new questions):', len(dB), 'rows from questions', sorted(dB.QuestionId.unique()), '- the model used for demo B was trained without these')
""")

md("""
## 7. Demo A: explanations to questions the tool was tested on
The 300 explanations come from the held-out test split, so the model has not seen them.
""")
code("""
def evaluate(pred, labels):
    d = pred.merge(labels.rename(columns={'row_id': 'id', 'status': 'true'}), on='id'); d = d[d.predicted_status != '']
    y, p = d.true.map({n: i for i, n in enumerate(NAMES)}).values, d.predicted_status.map({n: i for i, n in enumerate(NAMES)}).values
    a = d.decision == 'Auto-labelled'
    per = pd.DataFrame({n: dict(recall_all_rows=((p == i) & (y == i)).sum() / max((y == i).sum(), 1), share_sent_to_instructor=(~a[y == i]).mean(), rows=int((y == i).sum())) for i, n in enumerate(NAMES)}).T.round(3)
    return dict(n=len(d), coverage=float(a.mean()), acc_auto=float((p[a] == y[a]).mean()) if a.any() else float('nan'), acc_all=float((p == y).mean()),
                macro_f1_all=macro_f1(y, p), per_class=per, d=d.assign(correct=(p == y)))

LAB_A = pd.read_csv(OUT / 'demo_labels_known_questions.csv')
PRED_A = TOOL.predict(pd.read_csv(OUT / 'demo_students_known_questions.csv'))
EV_A = evaluate(PRED_A, LAB_A)
display(Markdown(BANNER))
print(f'{EV_A["n"]} explanations | auto-labelled {EV_A["coverage"]:.1%} | accuracy on auto-labelled {EV_A["acc_auto"]:.3f} | sent to instructor {1 - EV_A["coverage"]:.1%}')
print('Per-question report'); display(summarize(PRED_A))
print('Example explanations'); display(examples(PRED_A))
""")
code("""
print('Checked against the experts\\' labels (demo A, 300 explanations)')
print(f'  accuracy if every explanation is labelled: {EV_A["acc_all"]:.3f} | macro-F1: {EV_A["macro_f1_all"]:.3f}')
display(EV_A['per_class'])
PRED_A.to_csv(OUT / 'report_known_questions_predictions.csv', index=False); summarize(PRED_A).to_csv(OUT / 'report_known_questions_summary.csv', index=False)
""")
code("""
# the same check on the whole test split (5,000+ explanations)
PRED_T = TOOL.predict(te.rename(columns={'row_id': 'id'})[['id', 'QuestionText', 'MC_Answer', 'StudentExplanation']], cues=False)
EV_T = evaluate(PRED_T, te[['row_id', 'status']])
print(f'Full test split: {EV_T["n"]} explanations | auto-labelled {EV_T["coverage"]:.1%} at accuracy {shown_rate(EV_T["acc_auto"])} | all-rows accuracy {EV_T["acc_all"]:.3f}, macro-F1 {EV_T["macro_f1_all"]:.3f}')
PRED_T.to_csv(OUT / 'report_test_predictions.csv', index=False)
summarize(PRED_T).to_csv(OUT / 'report_test_summary.csv', index=False)
display(EV_T['per_class'])
""")

md("""
## 8. Demo B: explanations to questions the tool was not tested on
The model here was trained **without** these questions (the fold-0 model from Section 4), so to the tool they are new.
""")
code("""
BF = FOLD[f0]['model']
TOOL_B = Diagnoser(dict(wv=BF['wv'], cv=BF['cv'], clf=BF['clf'], names=NAMES, T_f=T_F, thr_f=THR_F, known=FOLD[f0]['known']))
LAB_B = pd.read_csv(OUT / 'demo_labels_new_questions.csv')
PRED_B = TOOL_B.predict(pd.read_csv(OUT / 'demo_students_new_questions.csv'))
EV_B = evaluate(PRED_B, LAB_B)
print(f'{EV_B["n"]} explanations | auto-labelled {EV_B["coverage"]:.1%} | sent to instructor {1 - EV_B["coverage"]:.1%}')
print(f'The tentative labels shown to the instructor are right {EV_B["acc_all"]:.1%} of the time (macro-F1 {EV_B["macro_f1_all"]:.3f}). The tool says so instead of auto-labelling.')
print('Reasons given:', PRED_B.reason.value_counts().to_dict())
display(summarize(PRED_B))
display(PRED_B[['predicted_status', 'confidence', 'decision', 'reason', 'explanation']].head(6))
assert not PRED_B.question_known.any() and PRED_B.confidence.isna().all()
assert PRED_B.decision.eq('Needs instructor review').all()
PRED_B.to_csv(OUT / 'report_new_questions_predictions.csv', index=False)
summarize(PRED_B).to_csv(OUT / 'report_new_questions_summary.csv', index=False)
""")

md("## 9. Where it fails")
code("""
d = EV_T['d']; d['conf'] = PRED_T.set_index('id').loc[d.id, 'confidence'].values
wrong = d[(d.decision == 'Auto-labelled') & (~d.correct)].sort_values('conf', ascending=False)
auto_count = int(d.decision.eq('Auto-labelled').sum())
error_rate = len(wrong) / auto_count if auto_count else None
print(f'Auto-labelled but wrong: {len(wrong)} of {auto_count} ({shown_rate(error_rate)}) on the full test split')
print('Most confident mistakes (true label vs prediction):')
display(wrong[['true', 'predicted_status', 'conf', 'explanation']].head(8).reset_index(drop=True))
a = d[d.decision == 'Auto-labelled']
print('Confusion matrix of the auto-labelled explanations (rows = expert label, columns = tool)')
display(pd.crosstab(a.true, a.predicted_status).reindex(index=NAMES, columns=NAMES, fill_value=0))
print('Share of each expert label sent to the instructor'); display(EV_T['per_class'][['share_sent_to_instructor', 'rows']])
""")

md("## 10. One explanation at a time")
code("""
def diagnose_one(question, answer, explanation, tool=None):
    tool = tool or TOOL
    r = tool.predict(pd.DataFrame({'question': [question], 'answer': [answer], 'explanation': [explanation]})).iloc[0]
    if not r.explanation: return 'No explanation was entered.'
    head = 'Auto-labelled' if r.decision == 'Auto-labelled' else 'Needs instructor review' + (f' ({r.reason})' if r.reason else '')
    note = '' if r.question_known else '\\nUnfamiliar question. The label below is tentative.'
    confidence = f' (confidence {r.confidence:.2f})' if pd.notna(r.confidence) else ''
    return f'{head}{note}\\nStatus: {r.predicted_status}{confidence}\\nCue words: {r.cue_words or "none"}'

q0 = M.iloc[0]
print(diagnose_one(q0.QuestionText, q0.MC_Answer, 'I just guessed because I was not sure how to do it'))
print()
print(diagnose_one('What is the area of a hexagon with side 4?', '24', 'I multiplied six times four'))
""")
UI_CELL = """
try:
    import gradio as gr
except ImportError:
    gr = None; print('gradio not installed: the functions above still work without it')

def ui_batch(file):
    path = getattr(file, 'name', file)
    df = pd.read_csv(path, keep_default_na=False)
    pred = TOOL.predict(df)
    out = OUT / 'report_predictions.csv'; pred.to_csv(out, index=False)
    return summarize(pred), pred.drop(columns=['question']), str(out)

def ui_single(question, answer, explanation):
    return diagnose_one(question, answer, explanation)

if gr is not None and os.environ.get('MISRA_LAUNCH_UI') == '1':
    with gr.Blocks(title='MISRA-EDU diagnostic prototype') as demo:
        gr.Markdown('# MISRA-EDU diagnostic prototype\\n' + BANNER)
        with gr.Tab('Upload a CSV'):
            gr.Markdown('Columns needed: question, selected answer, explanation (for example QuestionText, MC_Answer, StudentExplanation).')
            f = gr.File(label='CSV file', file_types=['.csv']); b = gr.Button('Analyse')
            s = gr.Dataframe(label='Per-question report'); dd = gr.Dataframe(label='Every explanation'); dl = gr.File(label='Download results')
            b.click(ui_batch, [f], [s, dd, dl])
        with gr.Tab('One explanation'):
            qb = gr.Textbox(label='Question', lines=2); ab = gr.Textbox(label='Selected answer'); eb = gr.Textbox(label='Student explanation', lines=3)
            go = gr.Button('Diagnose'); ob = gr.Textbox(label='Result', lines=6)
            go.click(ui_single, [qb, ab, eb], ob)
    demo.launch(share=False)
elif gr is not None:
    print('Set MISRA_LAUNCH_UI=1 and rerun this cell to launch the local interface.')
"""

md("## 11. Results summary and limitations")
code("""
metrics = {
    'source': {'dataset': 'MAP', 'data_sha256': DATA_HASH, 'split_sha256': SPLIT_HASH},
    'model': {'name': 'TF-IDF + linear SVM', 'C': MAIN['C'], 'validation_macro_f1': MAIN['val_f1']},
    'validation_policy': {'target_accuracy': CFG['target_acc'], 'min_coverage': CFG['min_cov'], 'threshold': THR_F},
    'familiar_test': {
        'rows': EV_T['n'], 'questions': int(te.QuestionId.nunique()), 'auto_labelled': auto_count,
        'sent_to_review': EV_T['n'] - auto_count, 'coverage': EV_T['coverage'],
        'accepted_accuracy': accepted_accuracy, 'accuracy': EV_T['acc_all'], 'macro_f1': EV_T['macro_f1_all'],
        'per_class': EV_T['per_class'].to_dict(orient='index'),
    },
    'unfamiliar_test': {
        'rows': len(OOF), 'questions': int(M.QuestionId.nunique()), 'folds': int(M.uq_fold.nunique()),
        'tentative_accuracy': ACC_U, 'macro_f1': F1_U, 'sent_to_review': len(OOF),
        'familiar_cutoff_coverage': float(mf.mean()), 'familiar_cutoff_accuracy': new_counterfactual_accuracy,
        'demo_rows': EV_B['n'], 'demo_accuracy': EV_B['acc_all'], 'demo_macro_f1': EV_B['macro_f1_all'],
    },
}
(OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding='utf-8')
display(Markdown(f'''
**Prototype results (keyword model, MAP explanation status; test split, never used for any choice)**

- **Known questions.** Auto-labelled {EV_T["coverage"]:.1%} of {EV_T["n"]:,} test explanations at {shown_rate(EV_T["acc_auto"])} accuracy (validation target {CFG["target_acc"]:.0%}, cutoff {threshold_text}); {1 - EV_T["coverage"]:.1%} sent to the instructor. Across all rows, accuracy is {EV_T["acc_all"]:.3f} and macro-F1 is {EV_T["macro_f1_all"]:.3f}.
- **Weakest status.** "Neither" is found {EV_T["per_class"].loc["Neither", "recall_all_rows"]:.1%} of the time, against {EV_T["per_class"].loc["Correct", "recall_all_rows"]:.1%} for Correct and {EV_T["per_class"].loc["Misconception", "recall_all_rows"]:.1%} for Misconception, and {EV_T["per_class"].loc["Neither", "share_sent_to_instructor"]:.1%} of "Neither" explanations are sent to the instructor.
- **New questions.** Across the five held-out-question folds the tentative labels have {ACC_U:.1%} accuracy and {F1_U:.3f} macro-F1. Every unfamiliar response goes to the instructor. Applying the familiar-question cutoff there would accept {mf.mean():.1%} at {shown_rate(new_counterfactual_accuracy)} accuracy.
- **Demo files.** `demo_students_known_questions.csv` and `demo_students_new_questions.csv` (300 explanations each) with expert labels in the matching `demo_labels_*` files.
'''))
""")
md("""
**Limitations (state these when presenting the prototype)**
- **Domain.** It was trained and tested on MAP: 15 multiple-choice maths questions. It is not evaluated for other subjects or courses, and no MISRA submissions were used.
- **New questions.** Its predictions on questions it has not been tested on are mostly unreliable, which is why the tool does not auto-label them.
- **Rare misconceptions.** It predicts only Correct, Misconception or Neither. It does not name the specific misconception.
- **Calibration** is estimated on one validation set from 15 questions; the confidence may be less accurate on other data.
- **Evidence.** The cue words are model cues and have not been validated as explanations.
- **Not tested.** Instructor time savings, usefulness and learning outcomes would need a user study. Any labelled output is evidence about one response and must be reviewed by an instructor, who keeps responsibility for interpretation and grades.
- **Integration.** This is a standalone prototype; it is not connected to MISRA-EDU, and it does not change grades or stored results.
- **Privacy.** Run the interface without a public link (`share=False`) so student text is not uploaded to a sharing service.
""")

md('## 12. Optional local interface')
code(UI_CELL)

def build(path):
    cells = []
    for kind, text in CELLS:
        if kind == 'code':
            ast.parse(text, filename=f'<prototype cell {len(cells) + 1}>')
        lines = text.split('\n'); s = [l + '\n' for l in lines[:-1]] + [lines[-1]]
        c = {'cell_type': kind, 'metadata': {}, 'source': s, 'id': uuid.uuid4().hex[:8]}
        if kind == 'code': c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
          'language_info': {'name': 'python'}, 'colab': {'provenance': []}}, 'nbformat': 4, 'nbformat_minor': 5}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate the MISRA-EDU Phase 3 notebook.')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'prototype' / 'misra_prototype.ipynb')
    args = parser.parse_args()
    build(args.output)
    print(args.output.resolve())
