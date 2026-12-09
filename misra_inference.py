"""Shared preprocessing, inference, and review policy for MISRA-EDU."""

import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import sparse


def norm_text(s): return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(s))).strip()


def featurize(wv, cv, txt): return sparse.hstack([wv.transform(txt), cv.transform(txt)]).tocsr()


def softmax(S, T):
    z = S / np.asarray(T, float).reshape(-1, 1) if np.ndim(T) else S / T
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def accepted_at(conf, threshold):
    return np.zeros(len(conf), dtype=bool) if threshold is None else conf >= threshold


ALIASES = dict(question=['questiontext', 'question', 'question_text'], answer=['mc_answer', 'selected_answer', 'selectedanswer', 'answer'],
               explanation=['studentexplanation', 'student_explanation', 'explanation', 'response'], id=['row_id', 'id', 'student_id', 'response_id'])


def standardize(df):
    cols = {c.lower().strip().replace(' ', '_'): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for k, al in ALIASES.items():
        hit = next((cols[a] for a in al if a in cols), None)
        if hit is None and k != 'id':
            raise ValueError(f'No column for "{k}". Expected one of {al}; found {list(df.columns)}')
        out[k] = df[hit] if hit is not None else np.arange(len(df))
    return out


class Diagnoser:
    def __init__(self, bundle): self.b = bundle

    def cue_words(self, expl, pred_idx, k=5):
        b = self.b; nw = len(b['wv'].vocabulary_)
        X = b['wv'].transform(list(expl)).tocsr(); W = b['clf'].coef_[:, :nw]; names = b['wv'].get_feature_names_out(); out = []
        for i in range(X.shape[0]):
            idx = X.indices[X.indptr[i]:X.indptr[i + 1]]; val = X.data[X.indptr[i]:X.indptr[i + 1]]
            c = val * W[pred_idx[i], idx]; top = np.argsort(-c)[:k]
            out.append(', '.join(names[idx[j]] for j in top if c[j] > 0))
        return out

    def predict(self, df, cues=True):
        b = self.b; d = standardize(df)
        d['explanation'] = d.explanation.fillna('').map(norm_text); d['question'] = d.question.map(norm_text); d['answer'] = d.answer.map(norm_text)
        known = d.question.str.lower().isin(b['known']).values
        empty = (d.explanation.str.len() == 0).values
        S = b['clf'].decision_function(featurize(b['wv'], b['cv'], d.explanation + ' [SEP] ' + d.question + ' ' + d.answer))
        P = softmax(S, b['T_f']); conf = P.max(1); pi = P.argmax(1)
        thr = b['thr_f']
        auto = known & ~empty & accepted_at(conf, thr)
        review_reason = 'low confidence' if thr is not None else 'no validated cutoff'
        reason = np.where(empty, 'no explanation', np.where(~known, 'unfamiliar question', np.where(auto, '', review_reason)))
        res = pd.DataFrame({'id': d.id.values, 'question': d.question.values, 'selected_answer': d.answer.values, 'explanation': d.explanation.values,
                            'predicted_status': np.where(empty, '', np.array(b['names'])[pi]), 'confidence': np.where(known & ~empty, conf, np.nan).round(3),
                            'decision': np.where(auto, 'Auto-labelled', 'Needs instructor review'), 'reason': reason, 'question_known': known})
        res['cue_words'] = self.cue_words(res.explanation, pi) if cues else ''
        res.loc[empty, 'cue_words'] = ''
        return res
