const byId = (id) => document.getElementById(id);
const phaseLinks = document.querySelectorAll('.phase-nav a');

function markCurrentPhase() {
  const requested = document.getElementById(location.hash.slice(1));
  const phase = requested?.closest('.section')?.id;
  for (const link of phaseLinks) {
    if (link.hash === '#' + phase) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}

markCurrentPhase();
window.addEventListener('hashchange', markCurrentPhase);

const studyToggle = byId('toggle-studies');
const studyGroups = document.querySelectorAll('#literature details');
studyToggle.hidden = false;
function syncStudyToggle() {
  studyToggle.textContent = [...studyGroups].every(group => group.open)
    ? 'Collapse all study groups'
    : 'Expand all study groups';
}
studyToggle.addEventListener('click', () => {
  const expand = ![...studyGroups].every(group => group.open);
  studyGroups.forEach(group => { group.open = expand; });
  syncStudyToggle();
});
studyGroups.forEach(group => group.addEventListener('toggle', syncStudyToggle));

const percent = (value) => value == null ? 'Unavailable' : new Intl.NumberFormat('en', {
  style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1,
}).format(value);
const number = new Intl.NumberFormat('en');
const benchmarks = [
  {
    name: 'MAP', title: 'Explanation status', metric: 'Macro-F1 · familiar questions · all fields',
    scope: '36,696 explanations across 15 maths questions. Predict Correct, Misconception, or Neither from the question, selected answer, and explanation.',
    finding: 'The lexical model is competitive. With all fields and unfamiliar questions, even the best of these four methods drops to 0.440.',
    scores: [['TF-IDF + SVM', .839], ['Frozen MiniLM', .735], ['DistilBERT', .846], ['MathBERT', .859]],
  },
  {
    name: 'SemEval', title: 'Short-answer assessment', metric: 'Macro-F1 · SciEntsBank unseen domains',
    scope: 'Classify short answers in Beetle and SciEntsBank using five native labels and the original unseen-answer, unseen-question, and unseen-domain tests.',
    finding: 'DistilBERT leads on the SciEntsBank unseen-domain split. No model consistently leads on unseen answers.',
    scores: [['Majority', .118], ['Lexical', .274], ['Frozen MiniLM', .172], ['DistilBERT', .374]],
  },
  {
    name: 'Eedi', title: 'Misconception retrieval', metric: 'MAP@25 · question and wrong option',
    scope: 'Rank descriptions from 2,587 catalog entries for 647 held-out labeled wrong options. All options for a question stay together in one split.',
    finding: 'Adapted MiniLM leads on question and wrong-option input. Performance on training-unseen catalog IDs varies by model.',
    scores: [['Popularity', .021], ['TF-IDF', .099], ['Frozen MiniLM', .136], ['Adapted MiniLM', .236]],
  },
  {
    name: 'MathDial', title: 'Tutoring dialogue retrieval', metric: 'MRR · cross-problem and same-problem candidates',
    scope: 'Rank teacher-described confusions using the maths problem, initial incorrect solution, and early learner turns.',
    finding: 'With 293 same-problem queries, adapted MiniLM is near chance. Early learner turns showed no detectable gain in this condition.',
    scores: [['Cross-problem random', .179], ['Cross-problem adapted MiniLM', .726], ['Same-problem random', .566], ['Same-problem adapted MiniLM', .570]],
  },
];

function readableMath(value) {
  return String(value ?? '')
    .replace(/\\[()[\]]/g, '')
    .replace(/\\(?:dfrac|tfrac|frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}/g, (_, top, bottom) =>
      [top, bottom].map((part) => /^[A-Za-z0-9.-]+$/.test(part.trim()) ? part.trim() : '(' + part.trim() + ')').join('/'))
    .replace(/\\(times|div|cdot|leq|geq|neq|pm)\b/g, (_, command) =>
      ({times: '×', div: '÷', cdot: '·', leq: '≤', geq: '≥', neq: '≠', pm: '±'})[command])
    .replace(/\\\s/g, ' ')
    .replace(/\\/g, '')
    .replace(/\s+([?!,.;:])/g, '$1')
    .trim();
}

function element(tag, value, className) {
  const item = document.createElement(tag);
  if (value !== undefined) item.textContent = value;
  if (className) item.className = className;
  return item;
}

function showBenchmark(benchmark) {
  const summary = element('div');
  summary.append(element('h3', benchmark.title), element('p', benchmark.scope), element('p', benchmark.finding));
  const scores = element('div', undefined, 'bars');
  scores.append(element('p', benchmark.metric, 'quiet'));
  for (const [label, score] of benchmark.scores) {
    const row = element('div', undefined, 'bar');
    const track = element('b');
    const fill = element('i');
    track.setAttribute('aria-hidden', 'true');
    fill.style.width = percent(score);
    track.append(fill);
    row.append(element('span', label), element('strong', score.toFixed(3)), track);
    scores.append(row);
  }
  byId('benchmark').replaceChildren(summary, scores);
}

for (const [index, benchmark] of benchmarks.entries()) {
  const button = element('button', benchmark.name);
  button.type = 'button';
  button.setAttribute('aria-pressed', String(index === 0));
  button.addEventListener('click', () => {
    for (const item of byId('benchmarks').children) item.setAttribute('aria-pressed', String(item === button));
    showBenchmark(benchmark);
  });
  byId('benchmarks').append(button);
}
showBenchmark(benchmarks[0]);

const evaluation = globalThis.MISRA_EVALUATION;
const byMode = evaluation?.demos ?? {};
let activeMode = 'known';
let shown = [];
const responseSelect = byId('response-select');

function renderResponse() {
  const position = responseSelect.selectedIndex;
  const result = shown[position];
  const target = byId('response');
  byId('previous').disabled = position <= 0;
  byId('next').disabled = position < 0 || position >= shown.length - 1;
  byId('demo-count').textContent = number.format(shown.length) + ' matching responses';
  if (!result) {
    target.replaceChildren(element('p', 'No examples match this review decision.'));
    return;
  }
  const details = element('dl');
  const review = result.decision === 'Needs instructor review';
  const fields = [
    ['Selected answer', readableMath(result.selected_answer)], ['Model label', result.predicted_status],
    ['Expert label', result.expert], ['Review reason', result.reason],
    ['Confidence', result.confidence ? percent(Number(result.confidence)) : ''],
    ['Model cues', readableMath(result.cue_words)],
  ];
  for (const [label, value] of fields) {
    if (value) details.append(element('dt', label), element('dd', value));
  }
  target.replaceChildren(
    element('p', result.decision, review ? 'decision review' : 'decision'),
    element('h3', readableMath(result.question)), element('blockquote', readableMath(result.explanation)), details,
  );
}

function updateResponses() {
  const filter = byId('review-filter').value;
  shown = (byMode[activeMode] || []).filter((row) => filter === 'all' || row.decision === filter);
  responseSelect.replaceChildren(...shown.map((row, index) => {
    const option = element('option', 'Response ' + (index + 1) + ' · ' + row.predicted_status);
    option.value = row.id;
    return option;
  }));
  responseSelect.disabled = !shown.length;
  renderResponse();
}

for (const button of byId('demo-modes').children) {
  button.addEventListener('click', () => {
    activeMode = button.dataset.mode;
    for (const item of byId('demo-modes').children) item.setAttribute('aria-pressed', String(item === button));
    byId('review-filter').value = 'all';
    updateResponses();
  });
}
byId('review-filter').addEventListener('change', updateResponses);
responseSelect.addEventListener('change', renderResponse);
for (const [button, step] of [['previous', -1], ['next', 1]]) {
  byId(button).addEventListener('click', () => {
    responseSelect.selectedIndex += step;
    renderResponse();
  });
}

if (evaluation) {
  const familiar = evaluation.metrics.familiar_test;
  const unfamiliar = evaluation.metrics.unfamiliar_test;
  for (const [value, label] of [
    [percent(familiar.accepted_accuracy), 'Accuracy among auto-labeled responses'],
    [percent(familiar.coverage), 'Familiar test responses auto-labeled'],
    [familiar.macro_f1.toFixed(3), 'Familiar-question macro-F1'],
    [unfamiliar.macro_f1.toFixed(3), 'Unfamiliar-question macro-F1'],
    [number.format(familiar.sent_to_review), 'Familiar responses sent to review'],
  ]) {
    const item = element('div');
    item.append(element('strong', value), element('span', label));
    byId('metrics').append(item);
  }
  updateResponses();
} else {
  byId('response').textContent = 'The saved evaluation is missing. Run showcase/pack.py from the project folder after completing the notebook.';
}
