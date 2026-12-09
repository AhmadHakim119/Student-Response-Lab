const byId = (id) => document.getElementById(id);
const percent = (value) => value == null ? 'Unavailable' : new Intl.NumberFormat('en', {
  style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1,
}).format(value);
const number = new Intl.NumberFormat('en');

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

const singleForm = byId('single-form');
const batchForm = byId('batch-form');
const singleResult = byId('single-result');
const batchResult = byId('batch-result');
const liveStatus = byId('live-status');
const submitButtons = [singleForm, batchForm].map((form) => form.querySelector('[type=submit]'));
const exampleButtons = [byId('known-example'), byId('new-example')];
const loadSample = byId('load-sample');
const PAGE_SIZE = 25;
let liveExamples;
let loadedExample;

function showLiveMode(mode) {
  for (const button of byId('live-modes').children) {
    const active = button.dataset.panel === mode;
    button.setAttribute('aria-pressed', String(active));
    byId(button.getAttribute('aria-controls')).hidden = !active;
  }
}

for (const button of byId('live-modes').children) {
  button.addEventListener('click', () => showLiveMode(button.dataset.panel));
}

async function checkModel() {
  [...submitButtons, ...exampleButtons].forEach((button) => { button.disabled = true; });
  try {
    if (location.protocol === 'file:') throw Error('Local server needed');
    const response = await fetch('/api/status');
    if (!response.ok) throw Error('Model unavailable');
    const status = await response.json();
    if (!status.model) throw Error('Model unavailable');
    liveStatus.textContent = 'Model connected';
    liveStatus.dataset.state = 'ready';
    submitButtons.forEach((button) => { button.disabled = false; });
    loadSample.disabled = false;
  } catch {
    liveStatus.textContent = 'Local server needed';
    liveStatus.dataset.state = 'offline';
    const command = element('code', 'python -B -m showcase.serve');
    const instructions = element('p', 'From the project folder, run ');
    instructions.append(command, ' and open ');
    const link = element('a', '127.0.0.1:8765');
    link.href = 'http://127.0.0.1:8765/#live';
    instructions.append(link, '.');
    singleResult.replaceChildren(element('h2', 'Start the live demo'), instructions);
    batchResult.replaceChildren(instructions.cloneNode(true));
    byId('csv-sample').hidden = true;
    return;
  }
  try {
    const response = await fetch('/api/examples');
    if (!response.ok) return;
    liveExamples = await response.json();
    exampleButtons.forEach((button) => { button.disabled = false; });
  } catch {
    // Manual scoring can continue if the built-in examples are unavailable.
  }
}
checkModel();

function loadExample(mode) {
  const row = liveExamples?.[mode];
  if (!row) return;
  loadedExample = row;
  for (const name of ['question', 'answer', 'explanation']) {
    singleForm.elements[name].value = readableMath(row[name]);
  }
  singleResult.replaceChildren(element('h2', 'Response decision'), element('p', 'Example loaded. Select Score response to run the saved model.'));
}

byId('known-example').addEventListener('click', () => loadExample('known'));
byId('new-example').addEventListener('click', () => loadExample('new'));

function decisionTag(row) {
  return element('span', row.decision, row.decision === 'Auto-labelled' ? 'decision' : 'decision review');
}

function renderSingle(row) {
  const details = element('dl', undefined, 'live-details');
  for (const [label, value] of [
    ['Review reason', row.reason],
    ['Confidence', row.confidence == null ? '' : percent(row.confidence)],
    ['Model cues', readableMath(row.cue_words)],
  ]) {
    if (value) details.append(element('dt', label), element('dd', value));
  }
  singleResult.replaceChildren(
    decisionTag(row),
    element('h2', row.predicted_status || 'No label'),
    details,
    element('p', 'The model scores explanation status. Final interpretation stays with the instructor.', 'quiet'),
  );
}

function scoredCsv(rows) {
  const columns = ['id', 'question', 'selected_answer', 'explanation', 'predicted_status', 'decision',
    'reason', 'confidence', 'question_known', 'cue_words'];
  function cell(value) {
    let text = String(value ?? '');
    if (typeof value === 'string' && /^(?:\s*[=+\-@]|[\t\r\n])/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  }
  const displayColumns = new Set(['question', 'selected_answer', 'explanation', 'cue_words']);
  return '\uFEFF' + [columns.join(','), ...rows.map((row) => columns.map((key) =>
    cell(displayColumns.has(key) ? readableMath(row[key]) : row[key])).join(','))].join('\r\n');
}

function renderBatch(result) {
  const {rows, auto_labelled: auto, sent_to_review: review} = result;
  const top = element('div', undefined, 'batch-summary');
  const stats = element('div', undefined, 'batch-counts');
  for (const [value, label] of [[rows.length, 'Scored'], [auto, 'Auto-labeled'], [review, 'Sent to review']]) {
    const item = element('div');
    item.append(element('strong', number.format(value)), element('span', label));
    stats.append(item);
  }
  const download = element('a', 'Download scored CSV', 'secondary');
  download.download = 'student-response-results.csv';
  download.href = 'data:text/csv;charset=utf-8,' + encodeURIComponent(scoredCsv(rows));
  top.append(stats, download);

  const filters = element('div', undefined, 'batch-toolbar');
  const label = element('label', 'Show ');
  const filter = element('select');
  for (const choice of ['All responses', 'Needs instructor review', 'Auto-labelled']) {
    filter.append(element('option', choice));
  }
  label.append(filter);
  const position = element('span', undefined, 'quiet');
  position.setAttribute('role', 'status');
  const back = element('button', 'Previous', 'secondary');
  const next = element('button', 'Next', 'secondary');
  const navigation = element('div', undefined, 'step');
  navigation.append(back, next);
  filters.append(label, position, navigation);

  const table = element('table');
  const headers = element('thead');
  const headerRow = element('tr');
  for (const name of ['Response', 'Model label', 'Decision', 'Confidence']) {
    const cell = element('th', name);
    cell.scope = 'col';
    headerRow.append(cell);
  }
  headers.append(headerRow);
  const body = element('tbody');
  table.append(headers, body);
  const scroll = element('div', undefined, 'batch-table');
  scroll.tabIndex = 0;
  scroll.setAttribute('role', 'region');
  scroll.setAttribute('aria-label', 'Scored responses');
  scroll.append(table);
  let page = 0;

  function update() {
    const visible = filter.selectedIndex === 0 ? rows : rows.filter((row) => row.decision === filter.value);
    const start = page * PAGE_SIZE;
    const end = Math.min(start + PAGE_SIZE, visible.length);
    position.textContent = visible.length ? `${start + 1}–${end} of ${number.format(visible.length)}` : 'No matching responses';
    back.disabled = page === 0;
    next.disabled = end === visible.length;
    body.replaceChildren(...visible.slice(start, end).map((row) => {
      const entry = element('tr');
      const source = element('details');
      const explanation = element('blockquote', readableMath(row.explanation) || 'No explanation');
      source.append(element('summary', 'Response ' + row.id), element('p', readableMath(row.question)),
        element('p', 'Selected answer · ' + readableMath(row.selected_answer)), explanation);
      const response = element('td');
      response.append(source);
      const decision = element('td');
      decision.append(decisionTag(row));
      if (row.reason) decision.append(element('div', row.reason, 'quiet'));
      entry.append(response, element('td', row.predicted_status || 'No label'), decision,
        element('td', row.confidence == null ? '—' : percent(row.confidence)));
      return entry;
    }));
  }
  filter.addEventListener('change', () => { page = 0; update(); });
  back.addEventListener('click', () => { page--; update(); });
  next.addEventListener('click', () => { page++; update(); });
  batchResult.replaceChildren(top, filters, scroll);
  update();
}

async function score(form, target, data, format, render) {
  const button = form.querySelector('[type=submit]');
  button.disabled = true;
  target.setAttribute('aria-busy', 'true');
  target.replaceChildren(element('p', 'Scoring with the saved model…'));
  try {
    const response = await fetch('/api/score', {method: 'POST', headers: {'Content-Type': format}, body: data});
    const scored = await response.json();
    if (!response.ok) throw Error(scored.error || 'Scoring failed.');
    render(scored);
  } catch (error) {
    const message = element('p', error.message, 'scoring-error');
    message.setAttribute('role', 'alert');
    target.replaceChildren(message);
  } finally {
    button.disabled = false;
    target.removeAttribute('aria-busy');
  }
}

singleForm.addEventListener('submit', (event) => {
  event.preventDefault();
  const inputs = Object.fromEntries(new FormData(singleForm));
  if (loadedExample) {
    for (const name of ['question', 'answer', 'explanation']) {
      if (inputs[name] === readableMath(loadedExample[name])) inputs[name] = loadedExample[name];
    }
  }
  score(singleForm, singleResult, JSON.stringify(inputs), 'application/json', (result) => renderSingle(result.rows[0]));
});

batchForm.addEventListener('submit', (event) => {
  event.preventDefault();
  const file = byId('live-csv').files[0];
  if (file) score(batchForm, batchResult, file, 'text/csv', renderBatch);
});

loadSample.addEventListener('click', async () => {
  const input = byId('live-csv');
  loadSample.disabled = true;
  try {
    const response = await fetch('/api/sample.csv');
    if (!response.ok) throw Error('The sample CSV could not load.');
    const transfer = new DataTransfer();
    transfer.items.add(new File([await response.blob()], 'student-response-sample.csv', {type: 'text/csv'}));
    input.files = transfer.files;
    const status = element('p', 'Sample loaded. Select Score CSV to run the saved model.');
    status.setAttribute('role', 'status');
    batchResult.replaceChildren(status);
  } catch (error) {
    const message = element('p', error.message, 'scoring-error');
    message.setAttribute('role', 'alert');
    batchResult.replaceChildren(message);
  } finally {
    loadSample.disabled = false;
  }
});
