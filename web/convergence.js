let convergenceController = null;
let convergenceRunning = false;
let convergenceAutoTimer = null;
let pendingAutoDataset = null;
let convergenceFunctions = [];
const convergenceVisible = Object.fromEntries(methods.map(m => [m.id, true]));
let convergenceGrid = [], convergenceErrors = {};
let convergenceRoundoff = {};
let rangeRequest = 0;
let automaticYRange = [-1, 1];
let selectedActivation = '';
let exportedModels = {};
let exportedModelMath = {};
let exportedLatex = {};
let fullAnalysisReportId = '';

$('download-full-report').addEventListener('click', async () => {
  const id = fullAnalysisReportId;
  if (!id) return;
  $('download-full-report').disabled = true;
  $('report-status').textContent = 'Preparing LaTeX report…';
  try {
    const result = await readJson(await fetch('/api/report?id=' + encodeURIComponent(id)), 'Could not prepare report');
    if (id !== fullAnalysisReportId) return;
    const url = URL.createObjectURL(new Blob([result.source], {type:'application/x-tex'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'curvelab_full_analysis.tex';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    $('report-status').textContent = 'Report downloaded.';
  } catch (e) {
    if (id === fullAnalysisReportId) $('report-status').textContent = e.message;
  } finally {
    if (id === fullAnalysisReportId) $('download-full-report').disabled = false;
  }
});

function resetFullReport() {
  fullAnalysisReportId = '';
  $('download-full-report').disabled = true;
  $('report-status').textContent = 'Run convergence to generate the report. Enable sampling to include interpolation, extrapolation and decision scores.';
}

function initDecisionFormulas() {
  const container = $('decision-formulas');
  const details = document.createElement('details');
  const title = document.createElement('summary');
  title.textContent = 'Expanded decision formulas';
  details.append(title);
  const latex = [];
  const symbols = [['nn','NN'], ['arnoldi','A'], ['chebyshev','Ch'], ['qr','QR']];
  const metrics = [['C','0.15'], ['R','0.25'], ['I','0.25'], ['E','0.35']];
  const sub = (base, index) => '<msub><mi>' + base + '</mi><mi>' + index + '</mi></msub>';
  for (const [, symbol] of symbols) {
    const terms = metrics.map(([metric, weight]) =>
      weight + '\\frac{' + metric + '_{\\max}-' + metric + '_{\\mathrm{' + symbol + '}}}{' +
      metric + '_{\\max}-' + metric + '_{\\min}}');
    latex.push('S_{\\mathrm{' + symbol + '}} &= ' + terms.join(' + '));
    const fractions = metrics.map(([metric, weight]) =>
      '<mrow><mn>' + weight + '</mn><mfrac><mrow>' + sub(metric,'max') + '<mo>−</mo>' +
      sub(metric,symbol) + '</mrow><mrow>' + sub(metric,'max') + '<mo>−</mo>' + sub(metric,'min') +
      '</mrow></mfrac></mrow>');
    const xml = '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow>' +
      sub('S',symbol) + '<mo>=</mo>' + fractions.join('<mo>+</mo>') + '</mrow></math>';
    const doc = new DOMParser().parseFromString(xml, 'application/xml');
    const view = document.createElement('div');
    view.className = 'math-view';
    view.append(document.importNode(doc.documentElement, true));
    details.append(view);
  }
  container.append(details);
  $('decision-latex').textContent = '\\begin{aligned}\n' + latex.join(' \\\\\n') + '\n\\end{aligned}\n' +
    'M^* = \\arg\\min_{m\\in\\{NN,A,Ch,QR\\}} S_m';
}

function showDecision(event) {
  const container = $('decision-results');
  container.replaceChildren();
  if (!event.available) {
    const message = document.createElement('p');
    message.className = 'hint';
    message.textContent = event.message;
    container.append(message);
    return;
  }
  const winners = event.winners;
  const winner = document.createElement('p');
  winner.className = 'decision-winner';
  winner.textContent = 'Selected ' + winners.map(id => methods.find(m => m.id === id).name).join(', ') +
    (event.estimated_reference ? ' · Estimated reference' : '');
  container.append(winner);
  const wrap = document.createElement('div');
  wrap.className = 'table-wrap';
  const table = document.createElement('table');
  const head = document.createElement('thead'), header = document.createElement('tr');
  for (const label of ['Method','C · FLOPs','R · Training RMSE','I · Interpolation RMSE','E · Extrapolation RMSE','Score']) {
    const cell = document.createElement('th'); cell.textContent = label; header.append(cell);
  }
  head.append(header); table.append(head);
  const body = document.createElement('tbody');
  const minScore = Math.min(...Object.values(event.results).map(r => r.score));
  for (const id of ['nn','arnoldi','chebyshev','qr']) {
    const result = event.results[id], row = document.createElement('tr');
    const name = document.createElement('td');
    name.textContent = methods.find(m => m.id === id).name + (winners.includes(id) ? ' · Selected' : '');
    row.append(name);
    for (const metric of ['C','R','I','E']) {
      const cell = document.createElement('td');
      cell.textContent = metric === 'C' ? workFmt(result.raw[metric]) : fmt(result.raw[metric]);
      if (result.raw[metric] === event.bounds[metric][0]) cell.className = 'decision-min';
      row.append(cell);
    }
    const score = document.createElement('td');
    score.textContent = result.score.toFixed(6);
    if (result.score === minScore) score.className = 'decision-min';
    row.append(score);
    body.append(row);
  }
  table.append(body); wrap.append(table); container.append(wrap);
  const details = document.createElement('details');
  const summary = document.createElement('summary');
  summary.textContent = 'Normalized decision matrix';
  details.append(summary);
  const normalized = document.createElement('table');
  const nh = document.createElement('thead'), nr = document.createElement('tr');
  for (const label of ['Method','C normalized','R normalized','I normalized','E normalized','Weighted score']) {
    const cell = document.createElement('th'); cell.textContent = label; nr.append(cell);
  }
  nh.append(nr); normalized.append(nh);
  const nb = document.createElement('tbody');
  for (const id of ['nn','arnoldi','chebyshev','qr']) {
    const row = document.createElement('tr'), result = event.results[id];
    const name = document.createElement('td');
    name.textContent = methods.find(m => m.id === id).name;
    row.append(name);
    for (const key of ['C','R','I','E','score']) {
      const value = key === 'score' ? result.score : result.normalized[key];
      const minimum = Math.min(...Object.values(event.results).map(r => key === 'score' ? r.score : r.normalized[key]));
      const cell = document.createElement('td');
      cell.textContent = value.toFixed(6);
      if (value === minimum) cell.className = 'decision-min';
      row.append(cell);
    }
    nb.append(row);
  }
  normalized.append(nb);
  const scroll = document.createElement('div'); scroll.className = 'table-wrap'; scroll.append(normalized);
  details.append(scroll); container.append(details);
}

function resetDecision() {
  const message = document.createElement('p');
  message.className = 'hint';
  message.textContent = 'Run convergence with sampling enabled to calculate scores.';
  $('decision-results').replaceChildren(message);
}

function convergenceIsRunning() { return convergenceRunning; }

function refreshConvergenceAfterApproximation() {
  if ($('auto-convergence').checked) syncConvergenceFromMain(true);
}

function syncConvergenceFromMain(autoRun = true) {
  const id = $('dataset').value;
  const select = $('convergence-dataset');
  if (![...select.options].some(option => option.value === id)) return;
  clearTimeout(convergenceAutoTimer);
  pendingAutoDataset = null;
  select.value = id;
  if (convergenceFunctions.length) syncConvergenceFunction();
  fillDatasetRange();
  resetConvergenceResults();
  convergenceStatus('Ready');
  if (convergenceRunning) convergenceController?.abort();
  if (autoRun && $('auto-convergence').checked) {
    pendingAutoDataset = id;
    convergenceAutoTimer = setTimeout(startPendingConvergence, 250);
  }
}

function startPendingConvergence() {
  if (!pendingAutoDataset || convergenceRunning) return;
  if (running) {
    convergenceAutoTimer = setTimeout(startPendingConvergence, 250);
    return;
  }
  const id = pendingAutoDataset;
  pendingAutoDataset = null;
  if (id === $('convergence-dataset').value && id === $('dataset').value && $('auto-convergence').checked) {
    runConvergence();
  }
}

function updateSampleControls() {
  const disabled = convergenceRunning || !$('sample-metrics').checked;
  for (const id of ['sample-distance', 'sample-seed', 'new-sample-seed']) $(id).disabled = disabled;
}

function showSampleMetrics(event) {
  const container = $('sample-results');
  container.replaceChildren();
  const note = document.createElement('p');
  note.className = 'hint';
  note.textContent = 'Seed ' + event.seed + ' · Training range [' + event.range.map(tick).join(', ') + ']' +
    (event.estimated_reference ? ' · Estimated reference uses endpoint values outside the data range.' : '');
  container.append(note);
  for (const region of ['interpolation', 'extrapolation']) {
    const data = event[region];
    const heading = document.createElement('h3');
    heading.textContent = region === 'interpolation' ? 'Interpolation' : 'Extrapolation';
    container.append(heading);
    const summary = document.createElement('div');
    summary.className = 'sample-summary';
    for (const m of methods) {
      const metric = data.metrics[m.id];
      const item = document.createElement('span');
      item.textContent = m.name + ' · RMSE ' + (metric ? fmt(metric.rmse) + ' (' + metric.count + '/10)' : '—');
      summary.append(item);
    }
    container.append(summary);
    const wrap = document.createElement('div');
    wrap.className = 'table-wrap';
    const table = document.createElement('table');
    const head = document.createElement('thead');
    const header = document.createElement('tr');
    for (const name of ['x', 'Reference', ...methods.flatMap(m => [m.name + ' value', m.name + ' |error|'])]) {
      const cell = document.createElement('th');
      cell.textContent = name;
      header.append(cell);
    }
    head.append(header);
    const body = document.createElement('tbody');
    for (const row of data.rows) {
      const tr = document.createElement('tr');
      const values = [row.x, row.reference, ...methods.flatMap(m =>
        [row.methods[m.id]?.value, row.methods[m.id]?.error])];
      for (const value of values) {
        const cell = document.createElement('td');
        cell.textContent = fmt(value);
        tr.append(cell);
      }
      body.append(tr);
    }
    table.append(head, body);
    wrap.append(table);
    container.append(wrap);
  }
}

function showModelSource(event) {
  const method = methods.find(m => m.id === event.method);
  if (!method || typeof event.source !== 'string') return;
  exportedModels[method.id] = event.source;
  exportedModelMath[method.id] = event.math;
  if (typeof event.latex_full === 'string') exportedLatex[method.id] = event.latex_full;
  $('download-convergence-latex').disabled = !methods.every(m => exportedLatex[m.id]);
  const container = $('model-sources');
  container.replaceChildren();
  for (const m of methods) {
    if (!exportedModels[m.id]) continue;
    const details = document.createElement('details');
    details.open = true;
    const summary = document.createElement('summary');
    summary.textContent = m.name + (m.id === 'nn' && selectedActivation ? ' · ' + selectedActivation : '');
    const code = document.createElement('pre');
    code.textContent = exportedModels[m.id];
    details.append(summary);
    appendModelMath(details, exportedModelMath[m.id]);
    const python = document.createElement('details');
    const pythonTitle = document.createElement('summary');
    pythonTitle.textContent = 'Python function';
    python.append(pythonTitle, code);
    details.append(python);
    container.append(details);
  }
  $('download-models').disabled = false;
}

$('download-convergence-latex').addEventListener('click', () =>
  downloadLatexDocument(exportedLatex, 'curvelab_convergence_functions.tex'));

$('download-models').addEventListener('click', () => {
  const sources = methods.map(m => exportedModels[m.id]).filter(Boolean);
  if (!sources.length) return;
  const url = URL.createObjectURL(new Blob([sources.join('\n')], {type:'text/x-python'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'curvelab_fitted_functions.py';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function updateActivationControls() {
  $('activation-selection').disabled = convergenceRunning || !$('search-activations').checked;
}

function showActivationSearch(event) {
  selectedActivation = event.selected + ' / ' + event.selected_optimizer;
  $('activation-results').hidden = false;
  $('activation-winner').textContent = 'Selected ' + selectedActivation +
    ' by ' + (event.criterion === 'true' ? 'true-function RMSE' : 'training RMSE') +
    ' · ' + (event.reused_count || 0) + ' reused · New training cost ' +
    workFmt(event.executed_cost_flops ?? event.total_cost_flops) + ' FLOPs';
  const rows = $('activation-result-rows');
  rows.replaceChildren();
  for (const result of event.results) {
    const row = document.createElement('tr');
    const selected = result.activation === event.selected && result.optimizer === event.selected_optimizer;
    if (selected) row.className = 'winner';
    for (const value of [result.activation + (selected ? ' · Selected' : '') + (result.reused ? ' · Reused' : ''), result.optimizer,
      result.error ? 'Failed' : fmt(result.train_rmse), result.error || fmt(result.true_rmse)]) {
      const cell = document.createElement('td');
      cell.textContent = value;
      row.append(cell);
    }
    rows.append(row);
  }
}

function initConvergenceLegend() {
  const legend = $('convergence-legend');
  for (const m of methods) {
    const label = document.createElement('label');
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = true;
    const dot = document.createElement('i');
    dot.style.background = m.color;
    const text = document.createElement('span');
    text.id = 'convergence-legend-' + m.id;
    text.textContent = m.name + ' · —';
    checkbox.addEventListener('change', () => {
      convergenceVisible[m.id] = checkbox.checked;
      drawConvergence(convergenceGrid, convergenceErrors);
    });
    label.append(checkbox, dot, text);
    legend.append(label);
  }
}

function updateRangeControls() {
  const custom = $('convergence-range-mode').value === 'custom';
  $('convergence-x-min').disabled = convergenceRunning || !custom;
  $('convergence-x-max').disabled = convergenceRunning || !custom;
}

async function fillDatasetRange() {
  const request = ++rangeRequest;
  if ($('convergence-range-mode').value !== 'custom') return;
  const dataset = $('convergence-dataset').value;
  const minBefore = $('convergence-x-min').value, maxBefore = $('convergence-x-max').value;
  try {
    const points = await readJson(await fetch('/api/data?id=' + encodeURIComponent(dataset)), 'Could not load dataset range');
    if (request !== rangeRequest || dataset !== $('convergence-dataset').value ||
        $('convergence-range-mode').value !== 'custom') return;
    if ($('convergence-x-min').value === minBefore) $('convergence-x-min').value = Math.min(...points.x);
    if ($('convergence-x-max').value === maxBefore) $('convergence-x-max').value = Math.max(...points.x);
  } catch (e) {
    if (request === rangeRequest) convergenceError(e.message);
  }
}

function syncConvergenceFunction() {
  const dataset = $('convergence-dataset').value;
  const preset = convergenceFunctions.find(f => f.datasets.includes(dataset)) ||
    convergenceFunctions.find(f => f.id === 'interpolated');
  $('function-preset').value = preset ? preset.id : 'custom';
  $('true-function').value = preset ? preset.source : 'def f_true(x):\n    return ';
  updateReferenceNotice();
}

function updateReferenceNotice() {
  $('interpolation-notice').hidden = !$('true-function').value.includes('dataset_interp(');
}

function fillFunctionPresets(presets) {
  convergenceFunctions = presets;
  const select = $('function-preset');
  select.replaceChildren(new Option('Custom function', 'custom'),
    ...presets.map(f => new Option(f.label, f.id)));
  syncConvergenceFunction();
}

function fillConvergenceDatasets(list, selected = $('convergence-dataset').value) {
  const select = $('convergence-dataset');
  const previous = select.value;
  select.replaceChildren();
  const groups = new Map();
  for (const d of list) {
    if (!groups.has(d.group)) {
      const group = document.createElement('optgroup');
      group.label = d.group;
      groups.set(d.group, group);
      select.append(group);
    }
    const option = document.createElement('option');
    option.value = d.id;
    option.textContent = d.label;
    groups.get(d.group).append(option);
  }
  if ([...select.options].some(o => o.value === selected)) select.value = selected;
  else if ([...select.options].some(o => o.value === $('dataset').value)) select.value = $('dataset').value;
  $('run-convergence').disabled = !select.value;
  if (select.value !== previous && convergenceFunctions.length) {
    syncConvergenceFunction();
    fillDatasetRange();
  }
}

function convergenceError(message = '') {
  $('convergence-error').textContent = message;
  $('convergence-error').hidden = !message;
}

function convergenceStatus(message) {
  $('convergence-status').textContent = message;
}

function drawConvergence(grid = [], errors = {}) {
  convergenceGrid = grid;
  convergenceErrors = errors;
  const chart = $('convergence-chart');
  chart.replaceChildren();
  const displayErrors = {};
  for (const [id, values] of Object.entries(errors)) {
    displayErrors[id] = $('hide-roundoff').checked
      ? values.map((v, i) => Math.abs(v) <= (convergenceRoundoff[id]?.[i] || 0) ? 0 : v)
      : values;
  }
  const left = 86, right = 742, top = 18, bottom = 282;
  let maxError = 0;
  for (const [id, values] of Object.entries(displayErrors)) {
    if (!convergenceVisible[id]) continue;
    for (const v of values) maxError = Math.max(maxError, Math.abs(v));
  }
  const yMax = maxError > 0 ? maxError * 1.1 : 1;
  automaticYRange = [-yMax, yMax];
  let yLo = -yMax, yHi = yMax;
  let scaleError = '';
  if ($('convergence-y-mode').value === 'custom') {
    const lo = $('convergence-y-min').valueAsNumber, hi = $('convergence-y-max').valueAsNumber;
    if (Number.isFinite(lo) && Number.isFinite(hi) && lo < hi && Number.isFinite(hi - lo)) {
      yLo = lo;
      yHi = hi;
    } else {
      scaleError = 'Enter finite error limits with minimum less than maximum.';
    }
  }
  $('convergence-scale-error').textContent = scaleError;
  $('convergence-scale-error').hidden = !scaleError;
  const xMin = grid.length ? grid[0] : 0;
  const xMax = grid.length ? grid[grid.length - 1] : 1;
  const px = x => left + (x - xMin) / (xMax - xMin || 1) * (right - left);
  const py = y => bottom - (y - yLo) / (yHi - yLo) * (bottom - top);
  for (let i = 0; i <= 4; i++) {
    const x = xMin + (xMax - xMin) * i / 4;
    const y = yLo + (yHi - yLo) * i / 4;
    chart.append(svg('line', {x1:px(x), x2:px(x), y1:top, y2:bottom, class:'grid'}));
    chart.append(svg('line', {x1:left, x2:right, y1:py(y), y2:py(y), class:'grid'}));
    chart.append(svg('text', {x:px(x), y:303, 'text-anchor':'middle'}, tick(x)));
    chart.append(svg('text', {x:left-8, y:py(y)+4, 'text-anchor':'end'}, tick(y)));
  }
  chart.append(svg('path', {d:`M${left} ${top}V${bottom}H${right}`, class:'axis', fill:'none'}));
  if (yLo <= 0 && yHi >= 0)
    chart.append(svg('line', {x1:left, x2:right, y1:py(0), y2:py(0), class:'zero-line'}));
  chart.append(svg('text', {x:right, y:324, 'text-anchor':'end'}, 'x'));
  const clip = svg('clipPath', {id:'convergence-clip'});
  clip.append(svg('rect', {x:left, y:top, width:right-left, height:bottom-top}));
  const defs = svg('defs', {});
  defs.append(clip);
  chart.append(defs);
  for (const m of methods) {
    const values = errors[m.id];
    const plotted = displayErrors[m.id];
    if (plotted && convergenceVisible[m.id]) {
      const d = plotted.map((y, i) => `${i ? 'L' : 'M'}${px(grid[i]).toFixed(2)} ${py(y).toFixed(2)}`).join(' ');
      chart.append(svg('path', {d, fill:'none', stroke:m.color, 'stroke-width':2.5,
        'stroke-linejoin':'round', 'stroke-linecap':'round', 'clip-path':'url(#convergence-clip)'}));
    }
    const scale = values ? Math.max(...values.map(Math.abs)) || 1 : 1;
    const rmse = values ? Math.sqrt(values.reduce((s, v) => s + (v / scale) ** 2, 0) / values.length) * scale : null;
    const name = m.id === 'nn' && selectedActivation ? m.name + ' (' + selectedActivation + ')' : m.name;
    $('convergence-legend-' + m.id).textContent = name + (rmse == null ? ' · —' : ` · RMSE ${fmt(rmse)}`);
  }
}

function lockMainForConvergence(locked) {
  for (const el of document.querySelectorAll('.setup input, .setup select, #add-dataset')) {
    if (el.id !== 'dataset') el.disabled = locked;
  }
  $('run').disabled = locked || !data;
}

function resetConvergenceResults() {
  resetFullReport();
  resetDecision();
  convergenceError();
  convergenceRoundoff = {};
  $('convergence-notes').replaceChildren();
  selectedActivation = '';
  exportedModels = {};
  exportedModelMath = {};
  exportedLatex = {};
  $('download-convergence-latex').disabled = true;
  $('download-models').disabled = true;
  $('model-sources').replaceChildren();
  const placeholder = document.createElement('p');
  placeholder.className = 'hint';
  placeholder.textContent = 'Functions will appear as fits finish.';
  $('model-sources').append(placeholder);
  $('activation-results').hidden = true;
  $('activation-result-rows').replaceChildren();
  $('sample-results').replaceChildren();
  const samplePlaceholder = document.createElement('p');
  samplePlaceholder.className = 'hint';
  samplePlaceholder.textContent = $('sample-metrics').checked ? 'Sampling results will appear after fitting.' : 'Sampling is disabled.';
  $('sample-results').append(samplePlaceholder);
  drawConvergence();
}

async function runConvergence() {
  if (convergenceRunning) {
    pendingAutoDataset = null;
    clearTimeout(convergenceAutoTimer);
    convergenceController?.abort();
    return;
  }
  pendingAutoDataset = null;
  clearTimeout(convergenceAutoTimer);
  resetConvergenceResults();
  const dataset = $('convergence-dataset').value;
  const source = $('true-function').value;
  const config = {
    dataset, true_function:source, epochs:Number($('epochs').value), depth:Number($('depth').value),
    width:Number($('width').value), batch_size:Number($('batch-size').value),
    activation:$('activation').value, optimizer:$('optimizer').value, degree_mode:$('degree').value
  };
  config.search_activations = $('search-activations').checked;
  config.full_report = true;
  config.activation_selection = $('activation-selection').value;
  config.sample_metrics = $('sample-metrics').checked;
  if (config.sample_metrics) {
    const distance = $('sample-distance').valueAsNumber, seed = $('sample-seed').valueAsNumber;
    if (!Number.isFinite(distance) || distance <= 0 || !Number.isInteger(seed) || seed < 0 || seed >= 2**32) {
      convergenceError('Enter a positive sampling distance and a whole-number seed from 0 to 4294967295.');
      return;
    }
    config.sample_fraction = distance / 100;
    config.sample_seed = seed;
  }
  if (!dataset || !source.trim()) {
    convergenceError('Select a dataset and enter a true function.');
    return;
  }
  if ($('convergence-range-mode').value === 'custom') {
    const minInput = $('convergence-x-min'), maxInput = $('convergence-x-max');
    const lo = minInput.valueAsNumber, hi = maxInput.valueAsNumber;
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo >= hi || !Number.isFinite(hi - lo)) {
      convergenceError('Enter finite x limits with minimum less than maximum.');
      return;
    }
    config.plot_range = [lo, hi];
  }
  convergenceRunning = true;
  const controller = new AbortController();
  convergenceController = controller;
  lockMainForConvergence(true);
  for (const el of $('convergence-controls').querySelectorAll('select, textarea, input, button')) {
    if (el.id !== 'run-convergence') el.disabled = true;
  }
  $('run-convergence').textContent = 'Stop convergence';
  convergenceStatus('Running');
  drawConvergence();
  try {
    const response = await fetch('/api/data?id=' + encodeURIComponent(dataset), {signal:controller.signal});
    const points = await readJson(response, 'Could not load dataset');
    const [lo, hi] = config.plot_range || [Math.min(...points.x), Math.max(...points.x)];
    const grid = Array.from({length:241}, (_, i) => lo + (hi - lo) * i / 240);
    config.batch_size = Math.min(config.batch_size, points.x.length);
    const runResponse = await fetch('/api/run', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify(config), signal:controller.signal});
    if (!runResponse.ok) await readJson(runResponse, 'Convergence failed');
    if (!runResponse.body) throw Error('The experiment did not provide a response stream.');
    const reader = runResponse.body.getReader(), decoder = new TextDecoder();
    let buffer = '', reference = null, doneEvent = false;
    const best = {}, errors = {};
    while (true) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), {stream:!done});
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === 'error') throw Error(event.error);
        if (event.type === 'activation_progress') {
          convergenceStatus(`${event.reused ? 'Reusing' : 'Training'} ${event.activation} / ${event.optimizer} (${event.index}/${event.count})`);
        }
        if (event.type === 'activation_search') {
          showActivationSearch(event);
          convergenceStatus('Fitting polynomials');
        }
        if (event.type === 'model') showModelSource(event);
        if (event.type === 'sample_metrics') showSampleMetrics(event);
        if (event.type === 'decision') showDecision(event);
        if (event.type === 'report_ready') {
          fullAnalysisReportId = event.id;
          $('download-full-report').disabled = false;
          $('report-status').textContent = 'Report available. It is prepared when you download it.';
        }
        if (event.type === 'reference') {
          if (!Array.isArray(event.values) || event.values.length !== grid.length || !event.values.every(Number.isFinite))
            throw Error('Invalid true-function values.');
          reference = event.values;
        }
        if (event.type === 'fit') {
          if (!reference || !validFit(event, grid.length)) throw Error('Invalid approximation response.');
          if (best[event.method] == null || event.rmse < best[event.method]) {
            best[event.method] = event.rmse;
            const difference = event.curve.map((y, i) => y - reference[i]);
            if (!difference.every(Number.isFinite)) throw Error('Error values exceed the numerical range.');
            errors[event.method] = difference;
            const referenceScale = Math.max(...reference.map(Math.abs));
            convergenceRoundoff[event.method] = event.curve.map((value, i) =>
              256 * Number.EPSILON * Math.max(Number.EPSILON * referenceScale, Math.abs(reference[i]), Math.abs(value)));
            drawConvergence(grid, errors);
          }
        }
        if (event.type === 'unavailable') {
          const item = document.createElement('p');
          item.className = 'hint';
          item.textContent = methods.find(m => m.id === event.method)?.name + ': ' + event.message;
          $('convergence-notes').append(item);
        }
        if (event.type === 'done') doneEvent = true;
      }
      if (done) break;
    }
    if (!doneEvent || buffer.trim()) throw Error('The convergence connection closed early.');
    convergenceStatus('Complete');
  } catch (e) {
    if (e.name === 'AbortError') convergenceStatus('Stopped');
    else {
      convergenceError(e.message);
      convergenceStatus('Error');
    }
  } finally {
    convergenceRunning = false;
    convergenceController = null;
    for (const el of $('convergence-controls').querySelectorAll('select, textarea, input, button')) el.disabled = false;
    updateRangeControls();
    updateActivationControls();
    updateSampleControls();
    $('run-convergence').textContent = 'Run convergence';
    lockMainForConvergence(false);
    if (pendingAutoDataset) setTimeout(startPendingConvergence, 0);
  }
}

$('run-convergence').addEventListener('click', runConvergence);
$('convergence-dataset').addEventListener('change', () => {
  pendingAutoDataset = null;
  clearTimeout(convergenceAutoTimer);
  resetConvergenceResults();
  convergenceStatus('Ready');
  syncConvergenceFunction();
  fillDatasetRange();
});
$('convergence-range-mode').addEventListener('change', () => {
  updateRangeControls();
  fillDatasetRange();
});
$('search-activations').addEventListener('change', updateActivationControls);
$('auto-convergence').addEventListener('change', () => {
  if (!$('auto-convergence').checked) {
    pendingAutoDataset = null;
    clearTimeout(convergenceAutoTimer);
  }
});
$('hide-roundoff').addEventListener('change', () => drawConvergence(convergenceGrid, convergenceErrors));
$('sample-metrics').addEventListener('change', updateSampleControls);
$('new-sample-seed').addEventListener('click', () => {
  const seed = new Uint32Array(1);
  crypto.getRandomValues(seed);
  $('sample-seed').value = String(seed[0]);
});
$('convergence-y-mode').addEventListener('change', () => {
  const custom = $('convergence-y-mode').value === 'custom';
  $('convergence-y-min').disabled = $('convergence-y-max').disabled = !custom;
  if (custom) {
    $('convergence-y-min').value = automaticYRange[0];
    $('convergence-y-max').value = automaticYRange[1];
  }
  drawConvergence(convergenceGrid, convergenceErrors);
});
for (const id of ['convergence-y-min', 'convergence-y-max']) {
  $(id).addEventListener('input', () => drawConvergence(convergenceGrid, convergenceErrors));
}
$('function-preset').addEventListener('change', () => {
  const preset = convergenceFunctions.find(f => f.id === $('function-preset').value);
  if (preset) $('true-function').value = preset.source;
  updateReferenceNotice();
});
$('true-function').addEventListener('input', () => {
  const preset = convergenceFunctions.find(f => f.source === $('true-function').value);
  $('function-preset').value = preset ? preset.id : 'custom';
  updateReferenceNotice();
});
$('convergence-upload').addEventListener('click', () => $('convergence-file').click());
$('convergence-file').addEventListener('change', async () => {
  const file = $('convergence-file').files[0];
  $('convergence-file').value = '';
  if (!file) return;
  convergenceError();
  try {
    const response = await fetch('/api/datasets', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({name:file.name, text:await file.text()})});
    const added = await readJson(response, 'Could not add dataset');
    const list = await readJson(await fetch('/api/datasets'), 'Could not load datasets');
    fillDatasets(list, $('dataset').value);
    fillConvergenceDatasets(list, added.id);
  } catch (e) { convergenceError(e.message); }
});

initConvergenceLegend();
initDecisionFormulas();
updateRangeControls();
updateActivationControls();
updateSampleControls();
drawConvergence();
Promise.all([
  fetch('/api/datasets').then(r => readJson(r, 'Could not load datasets')),
  fetch('/api/functions').then(r => readJson(r, 'Could not load function presets'))
]).then(([list, presets]) => {
  fillConvergenceDatasets(list);
  fillFunctionPresets(presets);
})
  .catch(e => convergenceError(e.message));
