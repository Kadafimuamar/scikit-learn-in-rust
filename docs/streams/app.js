'use strict';

// Rust computes the archived forecasts, matched targets and experiment windows.
// Practice scores for a reader's own guesses live only on this page.
const el = id => document.getElementById(id);
const text = (id, value) => { el(id).textContent = value; };
const number = (x, digits = 0) => x.toLocaleString('en-US', {
  minimumFractionDigits: digits, maximumFractionDigits: digits
});
const seconds = ms => `${number(ms / 1000, 2)} s`;
const mib = bytes => number(bytes / 2 ** 20, 2);
const stamp = ms => new Date(ms).toISOString().replace('T', ' ').slice(0, 19);
const clock = ms => new Date(ms).toISOString().slice(11, 23);
const methods = {online: 'Online', frozen: 'Frozen', persistence: 'Last reading'};
const colors = ['var(--orange)', 'var(--mint)', 'var(--muted)'];

async function load(path) {
  const res = await fetch(path);
  if (!res.ok) throw Error(`${path}: ${res.status}`);
  if (path.endsWith('.jsonl')) return (await res.text()).trim().split('\n').map(line => JSON.parse(line));
  return res.json();
}

function row(id, cells, selected = false) {
  const tr = document.createElement('tr');
  if (selected) tr.className = 'selected';
  for (const [i, value] of cells.entries()) {
    const cell = document.createElement(i ? 'td' : 'th');
    if (!i) cell.scope = 'row';
    cell.textContent = value;
    tr.append(cell);
  }
  el(id).append(tr);
}

function chart(id, xs, series, {label, cursor, flip, log = false, maxGap = Infinity}) {
  const svg = el(id);
  const width = svg.clientWidth, height = svg.clientHeight;
  const left = 68, right = width - 12, top = 24, bottom = height - 30;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.replaceChildren();
  function add(tag, attrs, value) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, attr] of Object.entries(attrs)) node.setAttribute(key, attr);
    if (value != null) node.textContent = value;
    svg.append(node);
  }
  const x = t => left + (right - left) * (t - xs[0]) / (xs.at(-1) - xs[0] || 1);
  const values = series.flat().filter(Number.isFinite);
  if (!values.length) {
    add('text', {x: left, y: height / 2}, 'No completed samples');
    return;
  }
  const scale = v => log ? Math.log10(v) : v;
  const min = Math.min(...values.map(scale)), max = Math.max(...values.map(scale));
  const pad = (max - min) * .08 || Math.max(.01, Math.abs(max) * .02);
  const lo = id === 'history' ? Math.max(0, min - pad) : min - pad, hi = max + pad;
  const y = v => top + (bottom - top) * (hi - scale(v)) / (hi - lo);
  const ticks = log ? [.01, .03, .1, .3, 1, 3] : Array.from({length: 5}, (_, i) => lo + (hi - lo) * i / 4);
  for (const v of ticks) {
    if (scale(v) < lo || scale(v) > hi) continue;
    add('line', {x1:left, x2:right, y1:y(v), y2:y(v), class:'grid'});
    const digits = (hi - lo) < .01 ? 5 : (hi - lo) < 1 ? 3 : (hi - lo) < 20 ? 2 : 0;
    add('text', {x:left - 7, y:y(v) + 4, 'text-anchor':'end'}, log ? v : Number(v.toFixed(digits)));
  }
  const mid = Math.floor(xs.length / 2);
  const indices = xs.length === 1 ? [0] : width > 430 && xs.length > 2 ? [0, mid, xs.length - 1] : [0, xs.length - 1];
  for (const i of indices) {
    const anchor = i === 0 ? 'start' : i === xs.length - 1 ? 'end' : 'middle';
    add('text', {x:x(xs[i]), y:height - 5, 'text-anchor':anchor}, label(xs[i]));
  }
  if (flip != null) {
    const pos = x(flip);
    add('line', {x1:pos,x2:pos,y1:top,y2:bottom,stroke:colors[1],'stroke-dasharray':'2 3'});
    add('text', {x:pos + 5, y:15, class:'flag'}, 'Rule flips');
  }
  for (const [k, data] of series.entries()) {
    let path = '';
    data.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      const connected = i > 0 && Number.isFinite(data[i - 1]) && xs[i] - xs[i - 1] <= maxGap;
      path += `${connected ? 'L' : 'M'}${x(xs[i])},${y(v)}`;
      if (xs.length < 40 || !connected) {
        add('circle', {cx:x(xs[i]), cy:y(v), r:2.4, fill:colors[k]});
      }
    });
    add('path', {d:path, fill:'none', stroke:colors[k], 'stroke-width':2, 'stroke-linejoin':'round',
      'stroke-dasharray':['none', '7 4', '2 4'][k]});
  }
  if (cursor != null) {
    const pos = x(xs[cursor]);
    add('line', {x1:pos,x2:pos,y1:top,y2:bottom,stroke:'var(--text)',opacity:.6});
    series.forEach((data, k) => {
      if (Number.isFinite(data[cursor])) add('circle', {cx:pos,cy:y(data[cursor]),r:5 - k,
        stroke:colors[k], 'stroke-width':2.5, fill:'var(--bg)'});
    });
  }
}

function trafficStudy({total, blocks, forecasts, unit}) {
  const select = el('lag-block');
  text('lag-rule', `Both models learned from the start. We counted forecasts issued from minute ${total.from_minute} onward. The extra input uses the closest reading to five minutes earlier, within 90 seconds. If none was available, we used zero for the change.`);
  blocks.forEach((b, i) => select.add(new Option(`Minutes ${b.from_minute}–${b.until_minute - 1}`, i)));
  function render() {
    const b = select.value === '' ? total : blocks[select.value];
    text('lag-scope', `${b.targets} targets · ${b.missing_lookback} without a lookback · ${unit}`);
    el('lag-scores').replaceChildren();
    for (const [key, name] of Object.entries({online:'Original', lookback:'With lookback', frozen:'Frozen', persistence:'Last reading'})) {
      const values = ['mae', 'rmse'].map(k => b.scores ? number(b.scores[key][k], 3) : '—');
      row('lag-scores', [name, ...values], key === 'lookback');
    }
    if (!b.scores) return text('lag-example', 'No shared targets in this block.');
    const p = forecasts.find(f => f.issue_minute >= b.from_minute && f.issue_minute < b.until_minute);
    const history = p.past ? `${p.source_s - p.past.event_s} seconds earlier it was ${p.past.value}` : 'there was no eligible earlier reading';
    text('lag-example', `First example · minute ${p.issue_minute}. The latest reading was ${p.persistence}; ${history}. The original model predicted ${number(p.online, 2)}, the extra feature model predicted ${number(p.lookback, 2)}, and the next reading was ${p.observed} ${unit}.`);
  }
  select.onchange = render;
  render();
}

function horizonStudy(study, feed) {
  const q = study?.feeds[feed];
  el('horizon-panel').hidden = !q;
  if (!q) return;
  const {later:c, forecasts, scores, unit} = q;
  text('horizon-counts', `From minute ${study.from_minute}, ${c.comparable} of ${c.issued} forecasts were scored on ${q.distinct_answers} distinct measurements. ${c.expired} expired, ${c.gap} crossed a gap, ${c.warmup} had no frozen forecast and ${c.pending} were still pending.`);
  text('horizon-unit', `Five-minute warning · ${unit} · errors across scored issues`);
  const slider = el('horizon-index');
  slider.max = Math.max(1, forecasts.length);
  slider.value = 1;
  slider.disabled = forecasts.length < 2;
  function render() {
    const p = forecasts[Number(slider.value) - 1];
    text('horizon-position', p ? `${slider.value} / ${forecasts.length}` : '—');
    el('horizon-scores').replaceChildren();
    if (!p) return text('horizon-example', 'No forecasts in this interval.');
    const why = {
      expired:'The first reading after five minutes was more than 390 seconds away.',
      gap:'A gap over three minutes cleared this forecast.',
      pending:'The recording ended before we could resolve this forecast.'
    };
    const answer = p.status === 'answered'
      ? `Measured ${clock(p.event_s * 1000)} UTC · ${number(p.lead_ms / 1000, 3)} s of warning. Observed ${number(p.observed)} ${unit}.${p.frozen == null ? ' Still warming up.' : ''}`
      : why[p.status];
    text('horizon-example', `Minute ${p.issue_minute} · issued ${clock(p.issued_ms)} UTC. ${answer}`);
    slider.setAttribute('aria-valuetext', el('horizon-example').textContent);
    for (const [key, name] of Object.entries(methods)) {
      const error = scores?.[key];
      row('horizon-scores', [name, ...[p[key], error?.mae, error?.rmse].map(v => v == null ? '—' : number(v, 3))]);
    }
  }
  slider.oninput = render;
  render();
}

function intervalStudy(study, feed, endpoints) {
  const q = study?.feeds[feed];
  el('band-panel').hidden = !q;
  if (!q) return;
  const {forecasts, unit} = q;
  const count = forecasts.length;
  const model = el('band-model'), slider = el('band-index');
  text('band-scope', `From minute ${study.from_minute}: ${count} of ${q.shared} shared targets had enough prior answers. These are the original forecast horizons, with online rate ${study.eta.toFixed(2)}.`);
  slider.max = Math.max(1, count);
  slider.value = 1;
  slider.disabled = count < 2;
  model.disabled = !count;
  const modes = [['fixed', 'Fixed'], ['rolling', 'Rolling']];
  function example() {
    const f = forecasts[Number(slider.value) - 1];
    text('band-position', f ? `${slider.value} / ${count}` : '—');
    el('bands').replaceChildren();
    if (!f) {
      slider.removeAttribute('aria-valuetext');
      return text('band-example', 'No forecasts with enough history in this interval.');
    }
    const p = f[model.value];
    const scale = Math.max(p.fixed, p.rolling, Math.abs(f.observed - p.center)) || 1;
    const digits = feed === 'weather' ? 3 : 2;
    for (const [key, name] of modes) {
      const bar = document.createElement('div'), track = document.createElement('span'), label = document.createElement('small');
      bar.setAttribute('role','listitem');
      track.style.setProperty('--lo', `${50 - 45 * p[key] / scale}%`);
      track.style.setProperty('--answer', `${50 + 45 * (f.observed - p.center) / scale}%`);
      label.textContent = `${number(p.center - p[key], digits)} to ${number(p.center + p[key], digits)} · ${p.error <= p[key] ? 'inside' : 'outside'}`;
      bar.append(name, track, label);
      el('bands').append(bar);
    }
    text('band-example', `Minute ${f.issue_minute} · ${f.available} answers known at ${clock(f.issued_ms)} UTC. Forecast ${number(p.center, digits)}; observed ${number(f.observed, digits)} ${unit}.`);
    slider.setAttribute('aria-valuetext', el('band-example').textContent);
  }
  function render() {
    const stats = q[model.value];
    const sides = endpoints.feeds[feed][model.value];
    text('band-unit', `${unit} · mean width and score across ${count} targets`);
    text('endpoint-caption', `${model.selectedOptions[0].textContent} · mean costs in ${unit}`);
    el('endpoint-costs').replaceChildren();
    el('band-scores').replaceChildren();
    for (const [key, name] of modes) {
      const m = stats?.[key];
      row('band-scores', [name, ...(m ? [`${m.covered}/${count}`, number(m.mean_width, 3), number(m.mean_score, 3)] : ['—', '—', '—'])]);
      const side = sides?.[key];
      row('endpoint-costs', [name, ...(side ? [`${side.below}/${side.above}`,
        number(20 * side.lower_pinball, 3), number(20 * side.upper_pinball, 3)] : ['—', '—', '—'])]);
    }
    text('band-result', stats ? `Mean score change, rolling minus fixed: ${number(stats.mean_score_delta, 3)} ${unit}. Negative favors the recent errors.` : 'No score yet.');
    example();
  }
  slider.oninput = example;
  model.onchange = render;
  render();
}

function brierParts(name, method) {
  const d = method?.decomposition;
  const score = x => x == null ? '—' : number(Math.abs(x) < 5e-7 ? 0 : x, 6);
  text('brier-caption', `${name} · five probability groups`);
  el('brier-parts').replaceChildren();
  row('brier-parts', ['Uncertainty', score(d?.uncertainty)]);
  row('brier-parts', ['− Resolution', score(d?.resolution)]);
  row('brier-parts', ['+ Reliability error', score(d?.reliability)]);
  row('brier-parts', ['= Grouped score', score(d?.grouped_brier)]);
  row('brier-parts', ['+ Within-group difference', score(d?.within_bin)]);
  row('brier-parts', ['= Original Brier', score(method?.brier)], true);
  if (!d) return text('brier-gap', 'No scored answers yet.');
  const gap = d.within_bin;
  text('brier-gap', Math.abs(gap) < 5e-7 ? 'The two scores agree to six decimal places.' :
    `Using the original probabilities ${gap < 0 ? 'lowered' : 'raised'} the loss by ${score(Math.abs(gap))}.`);
}

function changeStudy(study, feed) {
  const q = study?.feeds[feed];
  el('probability-panel').hidden = !q;
  if (!q) return;
  const {forecasts, later: c, scores} = q;
  const slider = el('probability-index'), reveal = el('reveal'), model = el('probability-model');
  const percent = p => `${number(100 * p, 1)}%`;
  const names = {online:'Online', frequency:'Frequency', no_change:'No change'};
  const swap = el('brier-swap');
  function example(swapped) {
    swap.setAttribute('aria-pressed', String(swapped));
    text('brier-pair', swapped ? 'P(change): 55%, 45% · Brier: 0.3025' :
      'P(change): 45%, 55% · Brier: 0.2025');
  }
  swap.onclick = () => example(swap.getAttribute('aria-pressed') !== 'true');
  example(false);
  text('probability-scope', `From minute ${study.from_minute}: ${c.scored} of ${c.issued} scored. ${c.gap} crossed a gap, ${c.nonpositive_lead} had no warning, ${c.warmup} lacked training and ${c.pending} remain open.`);
  slider.max = Math.max(1, forecasts.length);
  slider.value = 1;
  slider.disabled = forecasts.length < 2;
  reveal.disabled = !forecasts.length;
  model.disabled = !scores;
  function display(open) {
    reveal.setAttribute('aria-expanded', String(open));
    text('reveal', open ? 'Hide answer' : 'Reveal answer');
    el('answer').hidden = !open;
  }
  function question() {
    display(false);
    const p = forecasts[+slider.value - 1];
    text('probability-position', p ? `${slider.value} / ${forecasts.length}` : '—');
    slider.removeAttribute('aria-valuetext');
    if (!p) return text('probability-question', 'No questions issued in this period.');
    text('probability-question', `Minute ${p.issue_minute} · issued at ${clock(p.issued_ms)} UTC. Current value: ${number(p.current)}. Of ${p.answers} previous answers, ${p.changes} changed. Online: ${percent(p.online)} chance of change. Running frequency: ${percent(p.frequency)}. What do you expect?`);
    slider.setAttribute('aria-valuetext', el('probability-question').textContent);
    const outcomes = {
      gap: 'The measurement gap exceeded three minutes. This question was discarded.',
      nonpositive_lead: 'The next reading was already measured at issue time. It cannot score or train.',
      pending: 'The capture ended before the next accepted observation.'
    };
    if (p.status !== 'answered') return text('answer', outcomes[p.status]);
    const outcome = p.changed ? `Changed: ${number(p.current)} → ${number(p.observed)}.` :
      `No change: the next observation was also ${number(p.current)}.`;
    const scope = p.answers < study.warmup_updates ? ' Warm-up only.' : '';
    text('answer', `${outcome} Measured ${clock(p.event_s * 1000)}, received ${clock(p.received_ms)} UTC. Squared error: online ${number(p.online_loss, 4)}, frequency ${number(p.frequency_loss, 4)}.${scope}`);
  }
  function bins() {
    const method = scores?.[model.value];
    brierParts(names[model.value], method);
    const plot = el('reliability-bins');
    plot.replaceChildren();
    if (!method) return text('probability-hits', 'No scored answers yet.');
    text('probability-hits', `Predicted ${method.predicted_changes} changes and caught ${method.true_positives} of the ${scores.changes} actual changes.`);
    for (const [i, bin] of method.bins.entries()) {
      const group = document.createElement('div'), track = document.createElement('span'), caption = document.createElement('small');
      group.setAttribute('role', 'listitem');
      group.append(`${i * 20}–${(i + 1) * 20}%`, track, caption);
      if (bin.count) {
        track.className = 'populated';
        track.style.setProperty('--predicted', `${bin.predicted * 100}%`);
        track.style.setProperty('--observed', `${bin.observed * 100}%`);
        caption.textContent = `${percent(bin.predicted)} predicted · ${percent(bin.observed)} observed · n=${bin.count}`;
      } else caption.textContent = 'No answers';
      plot.append(group);
    }
  }
  text('probability-caption', scores ? `${scores.changes} changes in ${c.scored} answers (${percent(scores.prevalence)})` : 'No shared scores');
  el('probability-scores').replaceChildren();
  for (const [key, label] of Object.entries(names)) {
    const m = scores?.[key];
    row('probability-scores', [label, ...(m ? [number(m.brier, 4), percent(m.accuracy), number(m.f1, 3)] : ['—','—','—'])]);
  }
  text('probability-result', scores ? `Brier difference, online minus frequency: ${number(scores.mean_brier_delta, 5)}. Negative favors online.` : 'No comparison yet.');
  slider.oninput = question;
  reveal.onclick = () => display(el('answer').hidden);
  model.onchange = bins;
  question();
  bins();
}

function duplicateClue() {
  const slider = el('likelihood');
  function show() {
    const r = +slider.value;
    text('odds', `${r} : 1`);
    slider.setAttribute('aria-valuetext', `${r} to one`);
    const p = [r, r * r].map(odds => odds / (odds + 1));
    [...el('clues').children].forEach((bar, i) => {
      bar.querySelector('span').style.width = `${p[i] * 100}%`;
      bar.querySelector('output').value = `${number(p[i] * 100, 1)}%`;
    });
    text('clue-cost', `Chance of change: ${r}/${r + 1} once, ${r * r}/${r * r + 1} twice. If the reading repeats, the squared errors are ${number(p[0] ** 2, 4)} and ${number(p[1] ** 2, 4)}. The copy adds no information.`);
  }
  slider.oninput = show;
  show();
}

function decisions(forecasts) {
  const slider = el('alert-cut'), scored = forecasts.filter(p => p.scored);
  function show() {
    const cut = +slider.value;
    let tn = 0, fp = 0, fn = 0, tp = 0, ties = 0;
    for (const p of scored) {
      const gap = 100 * (p.recent_changes + 1) - cut * (p.recent_answers + 2);
      if (gap === 0) ties++;
      if (p.changed) {
        if (gap > 0) tp++; else fn++;
      } else if (gap > 0) fp++; else tn++;
    }
    text('alert-position', `${cut}%`);
    slider.setAttribute('aria-valuetext', `Alert above ${cut}%`);
    text('alert-caption', `${scored.length} answers · ${ties} at exactly ${cut}%`);
    el('alert-matrix').replaceChildren();
    row('alert-matrix', ['Repeat', tn, fp]);
    row('alert-matrix', ['Change', fn, tp]);
    text('alert-answer', scored.length
      ? `${fp} false alarms + 3 × ${fn} missed changes = ${fp + 3 * fn} points. ${tn + tp} correct calls.`
      : 'No scored answers yet.');
  }
  slider.oninput = show;
  el('alert-half').onclick = () => { slider.value = 50; show(); };
  el('alert-quarter').onclick = () => { slider.value = 25; show(); };
  show();
}

function pairedStudy(study, feed, method) {
  const q = study?.feeds[feed];
  const id = part => `${method}-${part}`;
  el(id('panel')).hidden = !q;
  if (!q) return;
  const {forecasts, later, scores, blocks} = q;
  const slider = el(id('index'));
  const recent = method === 'recent', label = recent ? 'Last 32' : 'Gaussian';
  if (recent) decisions(forecasts);
  const format = v => v == null ? '—' : number(v, 5);
  text(id('scope'), `Issues from minute ${study.from_minute}: ${later.scored} of ${later.issued} scored. ${later.gap} gaps, ${later.nonpositive_lead} without warning, ${later.warmup} in warm-up, ${later.pending} pending.`);
  text(id('caption'), scores ? `${scores.changes} changes in ${later.scored} answers (${number(scores.changes / later.scored * 100, 1)}%)` : 'No scores yet');
  el(id('scores')).replaceChildren();
  for (const [key, name] of [[method,label], ['frequency','All'], ['online','SGD']]) {
    const m = scores?.[key];
    row(id('scores'), [name, format(m?.brier), format(m?.log_loss), recent ? format(m?.average_precision) : m?.confident_errors ?? '—']);
  }
  text(id('result'), scores ? `Mean paired Brier difference, ${label} minus full history: ${format(scores.mean_brier_delta)}.` : 'No eligible answers to compare.');
  const table = el(id('blocks'));
  table.replaceChildren();
  for (const b of blocks) {
    row(id('blocks'), [`${b.from_minute}–${b.until_minute - 1}`, `${b.changes} / ${b.scored}`, format(b.mean_brier_delta)]);
  }
  slider.max = Math.max(1, forecasts.length);
  slider.value = 1;
  slider.disabled = forecasts.length < 2;
  function show() {
    const p = forecasts[+slider.value - 1];
    text(id('position'), p ? `${slider.value} / ${forecasts.length}` : '—');
    slider.removeAttribute('aria-valuetext');
    text(id('answer'), '');
    if (recent) {
      const strip = el('recent-history');
      strip.replaceChildren();
      strip.hidden = !p;
      strip.removeAttribute('aria-label');
      if (p) {
        const bits = p.recent_bits.toString(2).padStart(study.window, '0');
        for (let i = 0; i < bits.length; i++) {
          const tick = document.createElement('span');
          if (i < study.window - p.recent_answers) tick.className = 'unknown';
          else if (bits[i] === '1') tick.className = 'change';
          strip.append(tick);
        }
        strip.setAttribute('aria-label', `${p.recent_changes} changes in ${p.recent_answers} earlier answers, oldest first.`);
      }
    } else {
      text('gaussian-input', p ? `Inputs: scaled level ${format(p.features[0])}, size of last step ${format(p.features[1])}, change flag ${p.features[2]}. Trained on ${p.answers} earlier answers.` : '');
    }
    if (!p) return text(id('question'), 'No questions issued in this period.');
    const percent = x => `${number(x * 100, 1)}%`;
    const clue = recent ? `Recent: (${p.recent_changes} + 1) / (${p.recent_answers} + 2) =` : 'Gaussian:';
    text(id('question'), `Minute ${p.issue_minute} · issued at ${clock(p.issued_ms)} UTC. ${clue} ${percent(p[method])} chance of change. Full history: (${p.changes} + 1) / (${p.answers} + 2) = ${percent(p.frequency)}. SGD: ${percent(p.online)}.`);
    slider.setAttribute('aria-valuetext', el(id('question')).textContent);
    if (p.status === 'answered') {
      const result = p.changed ? `Changed: ${number(p.current)} → ${number(p.observed)}.` : `Repeated: ${number(p.current)}.`;
      const error = `Squared error: ${recent ? 'recent' : 'Gaussian'} ${format(p[method + '_loss'])}, full history ${format(p.frequency_loss)}.`;
      text(id('answer'), `${result} Measured ${clock(p.event_s * 1000)}, received ${clock(p.received_ms)} UTC. ${p.scored ? error : 'Warm-up only.'}`);
    } else {
      text(id('answer'), {pending:'Still waiting at the end of the recording.', gap:'Skipped: a gap exceeded three minutes.', nonpositive_lead:'Skipped: no warning before measurement.'}[p.status]);
    }
    blocks.forEach((b, i) => table.rows[i].classList.toggle('selected', b.from_minute <= p.issue_minute && p.issue_minute < b.until_minute));
  }
  if (!recent) {
    let worst = -1;
    forecasts.forEach((p, i) => {
      if (p.scored && (worst < 0 || p.gaussian_loss > forecasts[worst].gaussian_loss)) worst = i;
    });
    el('gaussian-worst').disabled = worst < 0;
    el('gaussian-worst').onclick = () => { slider.value = worst + 1; show(); };
  }
  slider.oninput = show;
  show();
}

function blendStudy(study, feed) {
  const {forecasts, scores, later} = study.feeds[feed];
  const slider = el('blend-index'), weight = el('blend-weight');
  const format = x => x == null ? '—' : number(x, 6);
  const percent = x => `${number(x * 100, 1)}%`;
  slider.max = Math.max(1, forecasts.length);
  slider.value = 1;
  slider.disabled = forecasts.length < 2;
  weight.value = 50;
  weight.disabled = !forecasts.length;
  text('blend-scope', `Learn from minute ${study.train_from_minute}. From minute ${study.from_minute}, ${later.scored} of ${later.issued} questions scored, ${later.pending} pending, ${later.issued - later.scored - later.pending} skipped.`);
  text('blend-result', scores ? `Mean paired Brier difference, learned minus equal: ${format(scores.mean_brier_delta)}. Negative favors the learned weight.` : 'No eligible answers to compare.');
  function draw() {
    if (!el('blend-panel').open || el('blend-panel').hidden) return;
    chart('blend-plot', forecasts.map(p => p.issue_minute),
      [forecasts.map(p => p.recent_weight), forecasts.map(() => .5)],
      {label: m => `Min ${m}`, cursor:+slider.value - 1});
  }
  function show() {
    const p = forecasts[+slider.value - 1], w = +weight.value / 100;
    text('blend-position', p ? `${slider.value} / ${forecasts.length}` : '—');
    text('blend-share', `${weight.value}%`);
    weight.setAttribute('aria-valuetext', `${weight.value}% on last 32`);
    el('blend-scores').replaceChildren();
    text('blend-answer', '');
    slider.removeAttribute('aria-valuetext');
    if (!p) return text('blend-question', 'No questions issued in this period.');
    text('blend-question', `Minute ${p.issue_minute} · ${clock(p.issued_ms)} UTC. After ${p.prior_updates} earlier answers the learned weight on the last 32 was ${percent(p.recent_weight)}. The rest went to GaussianNB.`);
    slider.setAttribute('aria-valuetext', el('blend-question').textContent);
    const guess = w * p.recent + (1 - w) * p.gaussian;
    const loss = v => p.scored ? (v - Number(p.changed)) ** 2 : null;
    for (const [key, label] of [['recent','Last 32'],['gaussian','Gaussian'],['equal','Equal'],['adaptive','Learned'],['guess','Yours']]) {
      const chance = key === 'guess' ? guess : p[key];
      row('blend-scores', [label, percent(chance), format(loss(chance)), format(scores?.[key])], key === 'guess');
    }
    if (p.scored) {
      const average = (loss(p.recent) + loss(p.gaussian)) / 2;
      text('blend-answer', `${p.changed ? 'Change' : 'Repeat'}: ${number(p.current)} → ${number(p.observed)}. The two losses average ${format(average)}. Averaging the forecasts first costs ${format(loss(p.equal))}, saving ${format((p.recent - p.gaussian) ** 2 / 4)}.`);
    } else text('blend-answer', p.status === 'pending' ? 'No answer before the recording ended.' : 'This question was not eligible for scoring.');
  }
  slider.oninput = () => { show(); draw(); };
  weight.oninput = show;
  el('blend-panel').ontoggle = draw;
  show();
  draw();
  return draw;
}

function sensitivityStudy(study, report) {
  const data = study.feeds[report.feed];
  const {all, blocks} = data;
  const slider = el('sensitivity-index'), method = el('sensitivity-method');
  const jump = el('sensitivity-jump');
  const format = v => v == null ? '—' : number(v, 6);
  const label = b => `${b.from_minute}–${b.until_minute - 1}`;
  const eligible = b => b.alone.targets > 0 && b.without.targets > 0;
  slider.max = blocks.length;
  slider.value = Math.max(1, blocks.findIndex(eligible) + 1);
  slider.disabled = blocks.length < 2;
  function draw() {
    if (!el('sensitivity-panel').open) return;
    const key = method.value;
    chart('sensitivity-plot', blocks.map(b => b.from_minute), [
      blocks.map(b => eligible(b) ? b.without[key] : null),
      blocks.map(() => all[key]), blocks.map(() => 0)
    ], {label:m => `Min ${m}`, cursor:+slider.value-1});
  }
  function show() {
    const b = blocks[+slider.value-1], key = method.value, range = data[key];
    text('sensitivity-position', `Min ${label(b)}`);
    slider.setAttribute('aria-valuetext', `Issues in minutes ${label(b)}`);
    text('sensitivity-caption', `Model MAE minus last reading MAE · ${report.unit}`);
    el('sensitivity-scores').replaceChildren();
    for (const [name, value] of [['All', all], ['This block', b.alone], ['Rest', b.without]]) {
      row('sensitivity-scores', [name, value.targets, format(value.online), format(value.frozen)], value === b.without);
    }
    let answer = 'No shared targets in this block.';
    if (b.alone.targets) {
      if (!b.without.targets) answer = 'No shared targets would remain.';
      else if (b.without[key] * all[key] < 0) answer = 'Omitting this block reverses the result.';
      else if (!b.without[key] || !all[key]) answer = 'At least one comparison is a tie.';
      else answer = 'The same forecast still has lower MAE.';
    }
    const span = range ? ` Range after omissions: ${format(range.min)} to ${format(range.max)} ${report.unit}. ${range.reversals} of ${range.omissions} omissions reversed the sign.` : '';
    text('sensitivity-answer', `${methods[key]} vs last reading. ${answer}${span}`);
    draw();
  }
  function select() {
    const key = method.value;
    let largest = -1, index = 0;
    blocks.forEach((b, i) => {
      if (!eligible(b)) return;
      const change = Math.abs(b.without[key] - all[key]);
      if (change > largest) { largest = change; index = i; }
    });
    jump.disabled = largest < 0;
    jump.onclick = () => { slider.value = index + 1; show(); };
    show();
  }
  slider.oninput = show;
  method.onchange = select;
  el('sensitivity-panel').ontoggle = draw;
  select();
  return draw;
}

function holdoutStudy(panel, holdout, report) {
  const split = holdout.feeds[report.feed];
  if (!split.later) throw Error('No later targets for this source');
  const {prefix_targets, crossing_targets, later_targets, rates, selected_eta, later} = split;
  const {unit} = report;
  if (panel === 'split') {
    text('selection', `The first ${holdout.prefix_minutes} minutes supplied ${prefix_targets} shared targets. ${prefix_targets ? 'Lower MAE wins, with ties going to 0.05.' : 'With no scores we kept 0.05.'} We chose ${selected_eta.toFixed(2)}. ${crossing_targets} pending forecasts crossed the split. They could still train the model but counted in neither score.`);
    text('later', `Later forecasts only · ${later_targets} targets · ${unit}`);
    el('holdout').replaceChildren();
    for (const [i, eta] of rates.entries()) {
      const mark = eta === selected_eta ? ' ✓' : '';
      row('holdout', [eta.toFixed(2) + mark, split.prefix_mae[i] == null ? '—' : number(split.prefix_mae[i], 4),
        number(later.online[i].mae, 4), number(later.online[i].rmse, 4)], eta === selected_eta);
    }
    row('holdout', ['Last reading', '—', number(later.persistence.mae, 4), number(later.persistence.rmse, 4)]);
    return;
  }
  if (panel === 'warning') {
    text('warning-scope', `Try three minimum lead times on the same ${later_targets} later targets. Online and frozen use the rate chosen on early data (${selected_eta.toFixed(2)}).`);
    text('warning-unit', `Two counts · then MAE on kept targets in ${unit}`);
    el('warning').replaceChildren();
    for (const w of later.warning) {
      const lead = w.minimum_s >= 300 ? `${w.minimum_s / 60} min` : `${w.minimum_s} s`;
      const scores = [w.online_mae, w.frozen_mae, w.persistence_mae];
      row('warning', [lead, w.targets, w.using_receipt, ...scores.map(v => v == null ? '—' : number(v, 3))]);
    }
    return;
  }
  function groups() {
    const mode = el('cost').value;
    const share = mode === 'contribution';
    text('change-scope', `Of ${later_targets} later targets, ${later.unchanged.targets} equaled the last reading at issue time. Repeating it was exact on those targets. The online and frozen models use the rate chosen on early data (${selected_eta.toFixed(2)}).`);
    text('cost-unit', `${el('cost').selectedOptions[0].text} · ${report.unit}`);
    text('denominator', share ?
      'Divide each group’s absolute misses by the total count. Add the two entries in a column to get that method’s later MAE, up to rounding.' :
      'Divide each group’s absolute misses by its own count. An empty group has no MAE. Do not add these two averages.');
    el('groups').replaceChildren();
    for (const [name, group] of [['Unchanged', later.unchanged], ['Changed', later.changed]]) {
      const values = Object.keys(methods).map(key => group[key][mode]);
      row('groups', [name, group.targets, ...values.map(v => v == null ? '—' : number(v, 4))]);
    }
  }
  el('cost').onchange = groups;
  groups();
}

function practice(pause) {
  const dialog = el('practice'), form = el('practice-form'), input = el('practice-input');
  const result = el('practice-result'), next = el('practice-next');
  let rows, report, index, count, totals;
  const display = x => number(x, report.feed === 'weather' ? 3 : 2);
  function ask() {
    const p = rows[index];
    const horizon = report.feed === 'weather' ? 'three six-minute ticks ahead' : 'the next accepted reading';
    text('practice-question', `Question ${count + 1} · ${stamp(p.issued_ms)} UTC. Predict ${horizon}. Last reading: ${display(p.persistence)} ${report.unit}.`);
    const history = rows.slice(Math.max(0, index - 4), index + 1);
    text('practice-history', history.map(r => display(r.persistence)).join(' → '));
    text('practice-answer', '');
    el('practice-scores').replaceChildren();
    result.hidden = true;
    form.hidden = false;
    input.value = '';
    if (dialog.open) input.focus();
  }
  function reset() {
    count = 0;
    totals = [0, 0, 0];
    index = Math.floor(rows.length / 2);
    if (rows.length) ask();
  }
  function reveal(guess) {
    if (!dialog.open || form.hidden || !Number.isFinite(guess)) return;
    const p = rows[index];
    form.hidden = true;
    count++;
    text('practice-answer', `Observed ${display(p.observed)} ${report.unit}, measured ${seconds(p.event_s * 1000 - p.issued_ms)} after issue. Answer received at ${clock(p.received_ms)} UTC.`);
    text('practice-count', `${count} answered · ${report.unit}`);
    for (const [i, value] of [guess, p.online, p.persistence].entries()) {
      const miss = Math.abs(value - p.observed);
      totals[i] += miss;
      row('practice-scores', [['You', 'Online', 'Last'][i], display(value), display(miss), display(totals[i] / count)], i === 0);
    }
    // Later weather questions may already have been issued while this one
    // was in flight. Never show the reader an answer from their future.
    do { index++; } while (index < rows.length && rows[index].issued_ms < p.received_ms);
    next.hidden = index === rows.length;
    result.hidden = false;
    if (next.hidden) el('practice-answer').append(' End of this recording.');
    (next.hidden ? el('practice-reset') : next).focus();
  }
  form.onsubmit = event => {
    event.preventDefault();
    if (input.reportValidity()) reveal(input.valueAsNumber);
  };
  el('practice-repeat').onclick = () => {
    if (!form.hidden) reveal(rows[index].persistence);
  };
  next.onclick = () => { if (!result.hidden && index < rows.length) ask(); };
  el('practice-reset').onclick = reset;
  el('practice-close').onclick = () => dialog.close();
  el('try-forecast').onclick = () => {
    pause();
    dialog.showModal();
    if (!form.hidden) input.focus();
  };
  return (track, source) => {
    if (dialog.open) dialog.close();
    rows = track;
    report = source;
    el('try-forecast').disabled = !rows.length;
    text('practice-source', el('feed').selectedOptions[0].textContent);
    text('practice-label', `Your forecast · ${report.unit}`);
    [input.min, input.max] = {weather:[-90,65], traffic:[0,20000], bikes:[0,100000]}[report.feed];
    reset();
  };
}

function replay(reports, timeline) {
  const slider = el('target');
  const preparePractice = practice(pause);
  let track, report, timer;
  function render() {
    if (!track.length) {
      chart('trace', [], [], {});
      return;
    }
    const i = Number(slider.value) - 1, p = track[i], method = el('method').value;
    const start = Math.max(0, Math.min(i - 12, track.length - 25));
    const visible = track.slice(start, start + 25);
    chart('trace', visible.map(r => r.event_s), [visible.map(r => r[method]), visible.map(r => r.observed)], {
      cursor:i - start, label:s => clock(s * 1000).slice(0, 5), maxGap:report.feed === 'weather' ? 360 : 180
    });
    text('position', `${i + 1} / ${track.length}`);
    text('issued', clock(p.issued_ms));
    text('measured', clock(p.event_s * 1000));
    text('received', clock(p.received_ms));
    const digits = report.feed === 'weather' ? 3 : 2;
    const lead = p.event_s * 1000 - p.issued_ms;
    const miss = Math.abs(p[method] - p.observed);
    text('lead', `${stamp(p.event_s * 1000).slice(0, 10)} UTC · ${seconds(lead)} of lead time. ${methods[method]} predicted ${number(p[method], digits)}; observed ${number(p.observed, digits)} ${report.unit}. Absolute miss: ${number(miss, digits)} ${report.unit}.`);
    slider.setAttribute('aria-valuetext', `${i + 1} of ${track.length}. ${el('lead').textContent}`);
    el('scores').replaceChildren();
    for (const [key, name] of Object.entries(methods)) {
      const e = report.errors[key];
      row('scores', [name, number(p[key], digits), number(e.mae, digits), number(e.rmse, digits)], method === key);
    }
  }
  function pause() {
    clearInterval(timer);
    timer = null;
    text('play', 'Play');
  }
  function select() {
    pause();
    report = reports.find(r => r.feed === el('feed').value);
    track = timeline[report.feed];
    preparePractice(track, report);
    slider.max = Math.max(1, track.length);
    slider.value = 1;
    el('play').disabled = slider.disabled = track.length < 2;
    el('method').disabled = !track.length;
    const {scheduled, skipped, accepted, outcomes, updates, scored, errors, unit} = report;
    text('scope', `${scored} shared targets · ${unit}`);
    const rejected = Object.entries(outcomes).filter(([k]) => k !== 'accepted')
      .map(([k, n]) => `${n} ${k.replaceAll('_', ' ')}`).join(', ') || 'none';
    text('quality', `${scheduled} scheduled polls, ${skipped} skipped, ${accepted} accepted. Other outcomes: ${rejected}. ${report.reset_gaps} gap resets, ${report.late_targets} targets already measured at issue time, ${updates} updates. Scoring starts when a frozen forecast is also available. Pending forecasts at the end have no score.`);
    const age = report.source_age_ms ? `At arrival, accepted readings had a median age of ${seconds(report.source_age_ms.p50)}.` : 'No accepted readings.';
    text('age', age + (report.lead_ms ? ` Median lead for shared targets: ${seconds(report.lead_ms.p50)}. They are different clocks.` : ''));
    el('calls').replaceChildren();
    for (const [name, q] of [['Fetch · ms', report.fetch_us], ['Predict · µs', report.predict_ns], ['Update · µs', report.update_ns]]) {
      row('calls', q ? [name, q.samples, ...[q.p50, q.p95, q.p99].map(t => number(t / 1000, 2))] : [name, 0, '—', '—', '—']);
    }
    render();
    if (!scored) {
      el('scores').replaceChildren();
      for (const id of ['issued', 'measured', 'received', 'position']) text(id, '—');
      text('lead', `${accepted} accepted readings · ${updates} updates · no shared targets yet.`);
      slider.removeAttribute('aria-valuetext');
      text('comparison', 'A score needs an answer to a forecast made after warm-up, with positive lead time. A missing score is not a zero error.');
      return;
    }
    const diff = errors.online.mae - errors.persistence.mae;
    const delta = Math.abs(diff).toPrecision(3);
    const result = Math.abs(diff) < 1e-9 ? 'matched the last reading' :
      `was ${delta} ${unit} ${diff < 0 ? 'lower' : 'higher'} than repeating the last reading`;
    text('comparison', `Across ${scored} targets, online mean absolute error ${result}. Compare the frozen model to see what changed after warm-up.`);
  }
  el('play').onclick = () => {
    if (timer) return pause();
    if (slider.value === slider.max) slider.value = 1;
    render();
    text('play', 'Pause');
    timer = setInterval(() => {
      slider.stepUp();
      render();
      if (slider.value === slider.max) pause();
    }, 650);
  };
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  slider.oninput = () => { pause(); render(); };
  el('feed').onchange = select;
  el('method').onchange = render;
  select();
  return render;
}

function drift(report) {
  const {windows, window: size, shift_after: flip, threshold, recovered_after: recovery} = report;
  const slider = el('block');
  const shock = windows.findIndex(w => w.first_row > flip);
  function render() {
    const i = Number(slider.value) - 1, w = windows[i];
    chart('shift', windows.map(v => v.first_row + size - 1),
      Object.keys(methods).map(m => windows.map(v => v[`${m}_rmse`])), {
        cursor:i, label:x => `Row ${x}`, log:true, flip
      });
    text('rows', `${w.first_row}–${w.first_row + size - 1}`);
    text('errors', Object.entries(methods).map(([key, name]) => `${name}: ${number(w[`${key}_rmse`], 4)}`).join('  ·  '));
    slider.setAttribute('aria-valuetext', `Rows ${el('rows').textContent}. ${el('errors').textContent}`);
  }
  slider.max = windows.length;
  slider.oninput = render;
  el('flip').onclick = () => { slider.value = shock + 1; render(); };
  const before = number(windows[shock - 1].online_rmse, 4), after = number(windows[shock].online_rmse, 4);
  text('recovery', `The online model’s RMSE jumped from ${before} to ${after}. Recovery means two consecutive post-change blocks at or below ${threshold}. ${recovery == null ? 'It did not recover during this run.' : `It reached that mark after ${recovery} new labels.`}`);
  el('flip').click();
  return render;
}

function compareSeeds({draws, medians, lower_shock, lower_end, faster_recovery, both_recovered}) {
  const select = el('seed');
  for (const [d] of draws) select.add(new Option(`Seed ${d.seed}`, d.seed));
  function render() {
    const pair = draws.find(([a]) => a.seed === Number(select.value));
    el('draws').replaceChildren();
    medians.forEach((m, i) => {
      const values = ['before', 'shock', 'end'].map(k =>
        number(pair ? pair[i][k].online_rmse : m[`${k}_rmse`], 5));
      row('draws', [number(m.rate, 2), ...values, (pair ? pair[i] : m).recovered_after ?? '—']);
    });
  }
  el('seed-panel').hidden = false;
  text('tradeoff', `Across ${draws.length} pairs, the larger step reduced shock error in ${lower_shock} and final error in ${lower_end}. Both rates recovered in ${both_recovered} pairs. The larger step recovered sooner in ${faster_recovery} of those.`);
  select.onchange = render;
  render();
}

function compareDelivery({schedules, warmup, shift_after: flip, window: size}) {
  const panel = el('batch-panel'), batch = el('batch-size'), seed = el('batch-seed');
  const immediate = schedules[0], shock = (flip - warmup) / size;
  schedules.forEach(({batch: n, first}, i) => {
    if (i) batch.add(new Option(n === first ? `${n}` : `${n} · first ${first}`, i));
  });
  for (const draw of immediate.draws) seed.add(new Option(`Seed ${draw.seed}`, draw.seed));
  batch.value = String(schedules.findIndex(s => s.batch === size && s.first === size));
  function render() {
    if (!panel.open) return;
    const delayed = schedules[batch.value];
    el('batch-scores').replaceChildren();
    const series = [delayed, immediate].map((s, i) => {
      const draw = s.draws.find(d => d.seed === Number(seed.value));
      const values = draw ? draw.rmse : s.median_rmse;
      const recovery = draw ? draw.recovered_after : s.median_recovery;
      const cells = [values[shock-1], values[shock], values.at(-1)].map(x => number(x, 4));
      row('batch-scores', [i ? 'Now' : 'Later', ...cells, recovery ?? '—'], !i);
      return values;
    });
    chart('batch-plot', series[0].map((_,i) => warmup + (i+1)*size), series,
      {label:x => `Row ${x}`, cursor:shock, flip, log:true});
    text('batch-missing', `${delayed.deliveries} deliveries after warm-up. Each forecast lacked ${number(delayed.mean_missing_labels, 2)} previous labels on average.`);
    const [q1, mid, q3] = delayed.shock_change;
    text('batch-result', `Across ${delayed.draws.length} paired seeds, the median change in shock RMSE was ${number(mid,4)} [${number(q1,4)}, ${number(q3,4)}]. Delayed error was higher in ${delayed.higher} and lower in ${delayed.lower}. Unrecovered: ${delayed.unrecovered}.`);
  }
  panel.hidden = false;
  panel.ontoggle = batch.onchange = seed.onchange = render;
  render();
  return render;
}

function compareResets({scenarios, warmup, shift_after: shift, threshold, window: size}) {
  const panel = el('alarm-panel'), scenario = el('alarm-case'), seed = el('alarm-seed');
  const slider = el('alarm-block'), jump = el('alarm-jump');
  for (const d of scenarios[0].draws) seed.add(new Option(`Seed ${d.seed}`, d.seed));
  const study = () => scenarios.find(s => s.regime === scenario.value);
  const draw = () => study().draws.find(d => d.seed === Number(seed.value));
  function render() {
    if (!panel.open) return;
    const d = draw(), i = Number(slider.value) - 1;
    const xs = d.windows.map((_, j) => warmup + (j + 1) * size);
    const [keep, reset] = d.windows[i];
    const series = [1, 0].map(k => d.windows.map(p => p[k]));
    chart('alarm-plot', xs, [...series, xs.map(() => threshold)],
      {label: x => `Row ${x}`, cursor:i, log:true});
    text('alarm-row', `Row ${number(xs[i])}`);
    const message = d.alarm === xs[i] ? 'Second high group. The reset takes effect next row.'
      : d.alarm && xs[i] > d.alarm ? 'The replacement has been learning since the signal.'
      : keep > threshold ? 'One high group. Wait for the next 16 answers.' : 'Below or at the threshold.';
    text('alarm-current', `Rows ${number(xs[i]-size+1)}–${number(xs[i])}: reset ${number(reset,4)}, continue ${number(keep,4)}. ${message}`);
  }
  function choose() {
    const s = study(), d = draw();
    slider.max = d.windows.length;
    slider.value = ((d.alarm ?? shift + 2*size) - warmup) / size;
    jump.disabled = !d.alarm || d.alarm > warmup + size*d.windows.length;
    el('alarm-scores').replaceChildren();
    for (const k of [1, 0]) {
      row('alarm-scores', [k ? 'Reset' : 'Continue', number(d.after[k],5), number(d.end[k],5)], k);
    }
    const outcome = !d.alarm ? 'No alarm. Both policies made identical predictions.'
      : d.false_alarm ? `False alarm at row ${number(d.alarm)}. The slope was unchanged.`
      : `Alarm at row ${number(d.alarm)}, after ${d.delay} answers under the changing rule.`;
    text('alarm-outcome', outcome);
    text('alarm-total', `Across ${s.draws.length} seeds, resetting lowered RMSE over rows 1,025–1,280 in ${s.after.lower}, raised it in ${s.after.higher} and tied in ${s.after.tied}. Median paired change: ${number(s.after.delta[1],5)}. False alarms: ${s.false_alarms}. No signal: ${s.missing}.`);
    render();
  }
  panel.hidden = false;
  panel.ontoggle = slider.oninput = render;
  scenario.onchange = seed.onchange = choose;
  jump.onclick = () => { slider.value = (draw().alarm - warmup) / size; render(); };
  choose();
  return render;
}

function median(values) {
  const sorted = values.toSorted((a, b) => a - b);
  const mid = sorted.length / 2;
  return (sorted[Math.floor(mid)] + sorted[Math.ceil(mid) - 1]) / 2;
}

function loadTest(runs) {
  const metrics = {
    memory: w => w.end_bytes / 2 ** 20,
    throughput: w => w.rows_per_second,
    error: w => w.online_rmse,
    predict: w => w.predict_ns?.p99 / 1000,
    update: w => w.update_ns?.p99 / 1000,
    response: w => w.response_ns?.p99 / 1e6,
    misses: w => w.late + w.dropped
  };
  function render() {
    const which = el('run').value, metric = el('metric').value;
    const {windows} = runs[which];
    chart('history', windows.map(w => w.until_s), [windows.map(metrics[metric])], {
      label:t => which !== 'unpaced' ? `${number(t / 60)} min` : `${t} s`
    });
  }
  function select() {
    const which = el('run').value, paced = which !== 'unpaced';
    const {report, windows} = runs[which];
    const {total:t, baseline_bytes:base, window_seconds:span} = report;
    const metric = el('metric');
    for (const opt of metric.options) opt.disabled = !paced && ['response', 'misses'].includes(opt.value);
    if (metric.selectedOptions[0].disabled) metric.value = 'memory';
    text('interval', `${windows.length} × ${span >= 60 ? `${span / 60} min` : `${span} s`} · window ends`);
    text('throughput', `${number(t.completed)} rows in ${number(t.elapsed_ns / 1e9, 3)} s · ${number(t.rows_per_second, 2)} rows/s including generation, scoring, timing and any scheduled waits.`);
    text('load-error', `Online RMSE: ${number(t.online_rmse, 5)} on completed rows. Here the rule flips every ${number(report.flip_every)} processed examples. Dropped work has no prediction and contributes no error.`);
    text('memory', `RSS: ${mib(base)} MiB after warm-up → ${mib(t.end_bytes)} MiB at the end. Peak sampled: ${mib(t.peak_bytes)} MiB across ${number(t.rss_samples)} samples. Sampling can miss short spikes.`);
    const quarter = Math.floor(windows.length / 4);
    const typical = group => number(median(group.map(w => w.end_bytes)) / 2 ** 20, 3);
    text('memory-quarters', paced && quarter
      ? `Median RSS at window ends: ${typical(windows.slice(0, quarter))} MiB over the first ${quarter} windows and ${typical(windows.slice(-quarter))} MiB over the last ${quarter}.`
      : '');
    const offered = t.completed + t.dropped;
    text('deadlines', paced ?
      `${number(t.dropped + t.late)} of ${number(offered)} offered rows missed the ${report.period_ms} ms deadline. ${number(t.late)} finished late. ${number(t.dropped)} more were dropped because their group was already a full period late. Dropped rows have no latency.` :
      'There is no deadline in this run. The processing loop works as fast as it can. Its rate is specific to this two-feature workload and machine.');
    text('system', `${report.system} · ${stamp(report.start_ms)} to ${stamp(report.end_ms)} UTC. Background work can affect these times.`);
    el('latencies').replaceChildren();
    for (const [name, q, div] of [['Predict µs',t.predict_ns,1e3], ['Update µs',t.update_ns,1e3], ['Response ms',t.response_ns,1e6]]) {
      if (q) row('latencies', [name, ...[q.p50, q.p95, q.p99, q.max].map(v => number(v / div, 3))]);
    }
    el('windows').replaceChildren();
    const latency = v => Number.isFinite(v) ? number(v, 3) : '—';
    for (const w of windows) {
      row('windows', [w.until_s, number(w.rows_per_second, 2), paced ? w.late : '—', paced ? w.dropped : '—',
        w.online_rmse == null ? '—' : number(w.online_rmse, 5),
        latency(metrics.predict(w)), latency(metrics.update(w)), latency(metrics.response(w)), mib(w.peak_bytes), mib(w.end_bytes)]);
    }
    render();
  }
  el('run').onchange = select;
  el('metric').onchange = render;
  select();
  return render;
}

function compareLoad({matched, baseline:report}, original, optimized) {
  const {pairs, shared_ms_per_pair, baseline, candidate, rows, deltas} = matched;
  text('shared', `Compare ${pairs} pairs of ${report.window_seconds}-second windows from the hours when both processes were running. Each pair shares ${number(shared_ms_per_pair / 1000, 3)} seconds. The two clocks started at different times.`);
  for (const [name, run] of [['Original', baseline], ['Optimized', candidate]]) {
    const t = run.window_p99;
    const median = (s, divisor) => s.samples ? number(s.median_ns / divisor, 3) : '—';
    row('paired', [name, median(t.predict, 1000), median(t.update, 1000),
      median(t.response, 1e6), `${number(100 * run.on_time_fraction, 3)}%`]);
  }
  const panel = el('match-panel'), menu = el('match-metric'), slider = el('match-index');
  const jump = el('match-jump'), indices = rows.map((_, j) => j + 1);
  slider.max = pairs;
  const largest = rows.reduce((i, r, j) =>
    Math.abs(r.delta.misses) > Math.abs(rows[i].delta.misses) ? j : i, 0);
  jump.disabled = rows[largest].delta.misses === 0;
  const signed = x => (x > 0 ? '+' : '') + number(x, Number.isInteger(x) ? 0 : 1);
  const missCount = run => run.dropped + run.late;
  text('matched-misses', `Across ${number(baseline.completed + baseline.dropped)} offers per build, the original missed ${number(missCount(baseline))} deadlines and the optimized build missed ${number(missCount(candidate))}. Total change: ${signed(missCount(candidate) - missCount(baseline))} rows.`);
  function render() {
    if (!panel.open) return;
    const i = +slider.value - 1, {baseline:a, candidate:b, delta} = rows[i];
    const key = menu.value, misses = key === 'misses', stats = deltas[key];
    const points = rows.map(r => misses ? r.delta.misses : r.delta[key] == null
      ? null : r.delta[key].ns / (key === 'response' ? 1000 : 1));
    chart('match-plot', indices, [points, rows.map(() => 0)], {label:n => `Pair ${n}`, cursor:i});
    text('match-position', `${i + 1} / ${pairs}`);
    const unit = misses ? 'rows' : 'ns';
    text('match-summary', stats.samples
      ? `Median change: ${signed(stats.median_x2/2)} ${unit} across ${stats.samples} pairs. ${stats.lower} lower, ${stats.tied} tied, ${stats.higher} higher. Negative favors the optimized build.`
      : 'No pairs with completed samples on both sides.');
    text('match-bounds', misses ? 'Miss counts are exact. Check the late and dropped rows separately below.'
      : stats.samples ? `Median allowing for bin rounding: ${signed(stats.lo_x2/2)} to ${signed(stats.hi_x2/2)} ns.` : '');
    text('match-caption', `Pair ${i + 1} · original #${a.window} and optimized #${b.window}`);
    el('match-values').replaceChildren();
    row('match-values', ['Start UTC', clock(a.start_ms), clock(b.start_ms)]);
    for (const [label, metric] of [['Late','late'], ['Dropped','dropped']]) {
      row('match-values', [label, number(a[metric]), number(b[metric])], misses);
    }
    const windows = [original[a.window-1], optimized[b.window-1]];
    for (const [label, metric] of [['Predict','predict'], ['Update','update'], ['Response','response']]) {
      const times = windows.map(w => w[metric+'_ns'] ? number(w[metric+'_ns'].p99) : '—');
      row('match-values', [label+' p99 ns', ...times], key === metric);
    }
    const d = delta[key];
    const latency = misses ? '' : d == null ? 'No paired p99. '
      : `Selected p99 change: ${signed(d.ns)} ns (${signed(d.lo)} to ${signed(d.hi)} with rounding). `;
    text('match-answer', `${latency}Change in missed deadlines: ${signed(delta.misses)} rows.`);
    slider.setAttribute('aria-valuetext', `${el('match-caption').textContent}. ${el('match-answer').textContent}`);
  }
  jump.onclick = () => { slider.value = largest + 1; render(); };
  menu.onchange = slider.oninput = panel.ontoggle = render;
  render();
  return render;
}

function simultaneous(data) {
  const panel = el('together-panel'), menu = el('together-metric'), slider = el('together-index');
  const studies = [data.comparison, data.control];
  const windows = studies[0].rows.map(r => r.baseline.window);
  const widest = data.widest_control_gap;
  const signed = x => (x > 0 ? '+' : '') + number(x, Number.isInteger(x) ? 0 : 1);
  const jump = el('together-jump');
  jump.disabled = widest.misses_c_minus_b === 0;
  const offered = 1000 * data.recording.window_seconds * windows.length;
  text('together-result', `Count windows 2–23 only: ${number(offered)} offers per worker. Total missed offers: B − A ${signed(data.misses_b_minus_a)}, C − B ${signed(data.misses_c_minus_b)}. Each window shares ${number(data.shared_ms_per_window / 1000, 3)} seconds across all three schedules.`);
  function render() {
    if (!panel.open) return;
    const i = +slider.value - 2, key = menu.value, misses = key === 'misses';
    const difference = r => misses ? r.delta.misses : r.delta[key]?.ns;
    const series = studies.map(m => m.rows.map(r => {
      const v = difference(r);
      return v == null ? null : v / (key === 'response' ? 1000 : 1);
    }));
    chart('together-plot', windows, series, {label:n => `#${n}`, cursor:i});
    const [ab, bc] = studies.map(m => m.rows[i]);
    const sides = [ab.baseline, ab.candidate, bc.candidate];
    text('together-position', `#${windows[i]}`);
    text('together-caption', `Window ${windows[i]} · deadline counts`);
    el('together-values').replaceChildren();
    for (const [label, value] of [['Late',w => w.late], ['Dropped',w => w.dropped], ['Missed',w => w.dropped + w.late]]) {
      row('together-values', [label, ...sides.map(w => number(value(w)))], label === 'Missed');
    }
    const describe = r => difference(r) == null ? 'no paired samples' :
      signed(difference(r)) + (misses ? ' rows' : ` ns (${signed(r.delta[key].lo)} to ${signed(r.delta[key].hi)})`);
    text('together-answer', `Window ${windows[i]}: B − A ${describe(ab)}; C − B ${describe(bc)}.`);
    const medians = studies.map(m => m.deltas[key].median_x2);
    text('together-note', misses
      ? 'A negative number means fewer misses for the worker named first. The totals include the same 22 windows even when all rows in a window are dropped.'
      : `Median p99 changes, B − A and C − B: ${medians.map(n => n == null ? 'unavailable' : signed(n/2)+' ns').join(' and ')}. Ranges above reflect histogram rounding. Only windows with completions on both sides contribute.`);
    slider.setAttribute('aria-valuetext', el('together-answer').textContent);
  }
  jump.onclick = () => { slider.value = widest.window; menu.value = 'misses'; render(); };
  slider.oninput = menu.onchange = panel.ontoggle = render;
  render();
  return render;
}

function csvScale(original, selected) {
  const mode = el('csv-mode'), reader = el('csv-reader');
  function show() {
    const {trials} = reader.value === 'selected' ? selected : original;
    el('csv-costs').replaceChildren();
    for (const trial of trials) {
      const run = trial[mode.value];
      const median = run.wall_ns.toSorted((a, b) => a - b)[1];
      row('csv-costs', [number(trial.rows), number(trial.rows * 1e9 / median),
        run.peak_bytes == null ? '—' : mib(run.peak_bytes), number(run.checkpoint_bytes)]);
    }
    const last = trials.at(-1), run = last[mode.value];
    const times = run.wall_ns.map(ns => number(ns / 1e6, 2)).join(', ');
    text('csv-trials', `Largest file: ${mib(last.csv_bytes)} MiB. Wall times: ${times} ms. The separate memory run collected ${number(run.rss_samples)} samples.`);
    text('csv-pause', `We paused after row ${number(last.pause)} with one open question. Processing the rest gave ${number(run.summary.scored)} scores in total and the exact same final bytes as reading the entire file at once.`);
  }
  mode.onchange = reader.onchange = show;
  show();
}

function onlineTimings(files) {
  const names = {
    buffer:'Probability buffer', transport:'Transport loop', rank:'Rolling rank',
    ap:'Average precision', log_loss:'Log loss', levels:'Discrete ranking', thresholds:'Decision thresholds',
    summary:'Regression checks', repeat:'Regression checks · repeat',
    direct:'Checked scalar update', 'direct-repeat':'Checked scalar update · repeat',
    gaussian:'GaussianNB loop', likelihood:'GaussianNB score staging',
    constant:'GaussianNB constant sensors', varying:'GaussianNB varying inputs',
    fields:'CSV trimming', errors:'Regression scores', indexed:'Rank index', reproduce:'Rebuild the lesson'
  };
  const menu = el('timing-group'), kind = el('timing-kind'), slider = el('timing-index');
  const experiments = [];
  const ratio = v => `${number(v, 3)}×`;
  for (const {file, groups} of files) {
    const title = names[file.slice(7, -4)];
    for (const group of groups) {
      const label = file === 'timing-levels.txt' ? group.label.split(',')[0] : group.label.split(' · ')[0];
      const name = groups.length === 1 ? title : `${title} · ${label}`;
      menu.add(new Option(name, experiments.length));
      experiments.push({file, group});
    }
  }
  function show() {
    const {group, file} = experiments[+menu.value];
    const unit = file === 'timing-reproduce.txt' ? 'poll' : 'row';
    const control = kind.value === 'control';
    const [left, right] = control ? ['B₁','B₂'] : ['A','B'];
    const methods = control ? `Both sides: ${group.b}.` : `A: ${group.a}. B: ${group.b}.`;
    text('timing-methods', methods);
    el('timing-source').href = file;
    const s = group[kind.value], i = +slider.value - 1;
    const pairs = group.rounds.map(r => r[kind.value]);
    const indices = pairs.map((_, j) => j + 1);
    if (el('timing-panel').open) {
      chart('timing-plot', indices, [pairs.map(p => p.ratio), pairs.map(() => 1)],
        {label: n => `Round ${n}`, cursor: i});
    }
    const r = group.rounds[i], p = pairs[i];
    text('timing-position', `${i + 1} / ${pairs.length}`);
    const order = r.right_first ? `${right} then ${left}` : `${left} then ${right}`;
    text('timing-pair', `Round ${i + 1} · ${r.control_first ? 'control' : 'comparison'} first. This pair ran ${order}. ${number(p.left_ns, 2)} ÷ ${number(p.right_ns, 2)} ns per ${unit} gives ${ratio(p.ratio)} using unrounded times.`);
    slider.setAttribute('aria-valuetext', el('timing-pair').textContent);
    text('timing-result', `Median paired ratio: ${ratio(s.median)}. Middle half: ${ratio(s.q1)} to ${ratio(s.q3)}. Ratio of separate medians: ${ratio(s.ratio_of_medians)}.`);
    text('timing-caption', `Nanoseconds per ${unit} · left ${left}, right ${right}`);
    el('timing-rows').replaceChildren();
    pairs.forEach((p, j) => row('timing-rows', [j + 1, group.rounds[j].right_first ? right : left,
      number(p.left_ns, 2), number(p.right_ns, 2), ratio(p.ratio)], j === i));
    text('timing-order', `Median with ${left} first: ${ratio(s.left_first)}. With ${right} first: ${ratio(s.right_first)}. The right side was faster in ${s.faster} of ${pairs.length} pairs.`);
  }
  menu.onchange = kind.onchange = slider.oninput = el('timing-panel').ontoggle = show;
  show();
  return show;
}

function compareTrials(studies) {
  const policy = el('wait-pair'), length = el('wait-length');
  // The reported value stays in the original bin even if capped at
  // the measured maximum. Integers here are nanoseconds, as in Rust.
  function floor({completed, response_ns:{p99}}) {
    if (completed < 100 || p99 < 64) return p99;
    const width = 2 ** (Math.floor(Math.log2(p99)) - 5);
    return Math.floor(p99 / width) * width;
  }
  function rounding(ranges) {
    const plot = el('rounding');
    plot.replaceChildren();
    const left = Math.min(0, ...ranges.map(r => r.lo));
    const right = Math.max(0, ...ranges.map(r => r.hi));
    const position = n => `${100 * (n - left) / (right - left || 1)}%`;
    plot.style.setProperty('--zero', position(0));
    let lower = 0, higher = 0;
    for (const [i, {lo, delta, hi}] of ranges.entries()) {
      if (hi < 0) lower++;
      if (lo > 0) higher++;
      const bar = document.createElement('div');
      bar.setAttribute('role', 'listitem');
      const label = hi < 0 ? 'lower' : lo > 0 ? 'higher' : 'unresolved';
      bar.title = `Pair ${i + 1}: ${number(lo)} to ${number(hi)} ns`;
      bar.setAttribute('aria-label', `${bar.title}, ${label}`);
      bar.textContent = i + 1;
      const track = document.createElement('span');
      track.style.setProperty('--lo', position(lo));
      track.style.setProperty('--hi', position(hi));
      track.style.setProperty('--dot', position(delta));
      bar.append(track, label);
      plot.append(bar);
    }
    // Keep even a one-nanosecond difference distinguishable from zero.
    const ns = value => number(value, Number.isInteger(value) ? 0 : 1);
    const min = ns(median(ranges.map(r => r.lo)));
    const max = ns(median(ranges.map(r => r.hi)));
    text('rounding-result', `Median difference: ${min} to ${max} ns after allowing for bin rounding. ${lower} lower, ${higher} higher, ${ranges.length - lower - higher} unresolved.`);
  }
  function render() {
    const study = studies[length.value];
    const burst = length.value === 'burst', control = policy.value === 'control';
    policy.options[0].textContent = burst ? 'Copy vs reuse weights' : 'One sleep vs up to two';
    policy.options[1].textContent = burst ? 'Same-build control' : 'Same-policy control';
    text('wait-method', burst
      ? (control ? 'Both sides reuse the fitted coefficients. Each trial runs in a fresh process.' :
        'A copies the coefficients before updating. B checks the changes and writes them in place. Both sleep once before each burst and learn one row at a time.')
      : (control ? 'Both sides sleep until the next group is due.' :
        'A sleeps until the next group is due. B asks to wake up 2 ms early, then sleeps again if time remains.'));
    const pairs = study.pairs.filter(p => p.control === control);
    const windowOf = t => burst ? t.report.total : t.window;
    const changes = [], ranges = [];
    el('waits').replaceChildren();
    for (const [i, pair] of pairs.entries()) {
      const A = windowOf(pair.baseline), B = windowOf(pair.candidate);
      const a = A.response_ns.p99, b = B.response_ns.p99;
      ranges.push({lo:floor(B) - a, delta:b - a, hi:b - floor(A)});
      changes.push(b - a);
      row('waits', [i + 1, pair.baseline_first ? 'A' : 'B', ...[a, b, b - a].map(v => number(v / 1e6, 3))]);
    }
    const lower = changes.filter(v => v < 0).length;
    rounding(ranges);
    const first = windowOf(pairs[0].baseline);
    const offered = pairs.length * (first.completed + first.dropped);
    text('wait-result', `B had lower response p99 in ${lower} of ${pairs.length} pairs. Median difference: ${number(median(changes) / 1e6, 3)} ms. Each side was offered ${number(offered)} rows.`);
    el('burst-note').hidden = !burst || control;
    el('heavy-note').hidden = length.value !== 'heavy' || control;
    el('long-note').hidden = length.value !== 'long' || control;
    el('wait-cost').replaceChildren();
    const sides = [pairs.map(p => p.baseline), pairs.map(p => p.candidate)];
    const sum = (trials, get) => trials.reduce((s, t) => s + get(t), 0);
    const show = (name, value) => row('wait-cost', [name, ...sides.map(value)]);
    for (const [key, label, unit] of [['predict_ns','Predict µs',1e3], ['update_ns','Update µs',1e3], ['response_ns','Response ms',1e6]]) {
      show(label, trials => number(median(trials.map(t => windowOf(t)[key].p99)) / unit, 3));
    }
    show('On time', trials => `${number(100 * sum(trials, t => windowOf(t).completed - windowOf(t).late) / offered, 3)}%`);
    show('Late', trials => number(sum(trials, t => windowOf(t).late)));
    show('Dropped', trials => number(sum(trials, t => windowOf(t).dropped)));
    if (!burst) show('Sleep requests', trials => number(sum(trials, t => t.sleeps)));
  }
  policy.onchange = length.onchange = render;
  render();
}

// Keep the replay usable without any of the optional studies. Share in-flight
// reads (e.g. the same log feeds two charts), but allow a failed read to retry.
const studies = new Map();
function request(path) {
  if (!studies.has(path)) {
    studies.set(path, load(path).catch(error => {
      studies.delete(path);
      throw error;
    }));
  }
  return studies.get(path);
}

function study(id, paths, mount, available) {
  const panel = el(id), fold = panel instanceof HTMLDetailsElement;
  const status = document.createElement('p');
  status.className = 'study-status note';
  status.setAttribute('role', 'status');
  panel.append(status);
  panel.dataset.study = 'idle';
  const feed = () => el('feed').value;
  let data, source, draw;
  async function show() {
    if (panel.hidden || (fold && !panel.open) || panel.dataset.study === 'loading') return;
    if (data && (!available || source === feed())) return;
    panel.dataset.study = 'loading';
    status.hidden = false;
    status.textContent = 'Loading recorded results…';
    try {
      data ??= await Promise.all(paths.map(request));
      // A reader can change the source while the network request is pending.
      // Read it only now, and never reveal a transport panel for weather.
      if (panel.hidden) {
        panel.dataset.study = 'idle';
        return;
      }
      panel.dataset.study = 'ready';
      status.hidden = true;
      if (draw) window.removeEventListener('resize', draw);
      draw = mount(...data);
      source = feed();
      if (draw) window.addEventListener('resize', draw);
    } catch (error) {
      data = undefined;
      panel.dataset.study = 'error';
      status.hidden = false;
      status.textContent = `Could not load this study: ${error.message}. `;
      const retry = document.createElement('button');
      retry.type = 'button';
      retry.textContent = 'Retry';
      retry.onclick = show;
      status.append(retry);
    }
  }
  panel.hidden = false;
  if (fold) {
    panel.addEventListener('toggle', show);
    if (available) {
      const select = () => {
        panel.hidden = !available(feed());
        show();
      };
      el('feed').addEventListener('change', select);
      select();
    } else show();
  } else if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        observer.disconnect();
        show();
      }
    }, {rootMargin:'160px'});
    observer.observe(panel);
  } else show();
}

function optionalStudies(reports) {
  const feed = () => el('feed').value;
  const all = () => true, transport = f => f !== 'weather';
  study('sensitivity-panel', ['sensitivity.json'], data =>
    sensitivityStudy(data, reports.find(r => r.feed === feed())), all);
  for (const key of ['split', 'change', 'warning']) {
    study(key+'-panel', ['holdout.json'], data =>
      holdoutStudy(key, data, reports.find(r => r.feed === feed())), all);
  }
  study('traffic-panel', ['traffic.json'], trafficStudy, f => f === 'traffic');
  study('horizon-panel', ['horizon.json'], data => horizonStudy(data, feed()), transport);
  study('band-panel', ['intervals.json', 'endpoints.json'], (data, costs) =>
    intervalStudy(data, feed(), costs), all);
  study('probability-panel', ['changes.json'], data => changeStudy(data, feed()), transport);
  study('recent-panel', ['recent.json'], data => pairedStudy(data, feed(), 'recent'), transport);
  study('gaussian-panel', ['gaussian.json'], data => {
    duplicateClue();
    pairedStudy(data, feed(), 'gaussian');
  }, transport);
  study('blend-panel', ['blend.json'], data => blendStudy(data, feed()), transport);
  study('drift-example', ['drift.json'], drift);
  study('seed-panel', ['drift-seeds.json'], compareSeeds);
  study('batch-panel', ['drift-batches.json'], compareDelivery);
  study('alarm-panel', ['drift-alarms.json'], compareResets);
  study('load-example', [
    'paced/report.json', 'paced/windows.jsonl', 'unpaced/report.json',
    'unpaced/windows.jsonl', 'optimized/report.json', 'optimized/windows.jsonl'
  ], (paced, pacedWindows, unpaced, unpacedWindows, optimized, optimizedWindows) => loadTest({
    paced:{report:paced, windows:pacedWindows}, unpaced:{report:unpaced, windows:unpacedWindows},
    optimized:{report:optimized, windows:optimizedWindows}
  }));
  study('load-pairs', ['load-comparison.json', 'paced/windows.jsonl', 'optimized/windows.jsonl'], compareLoad);
  study('together-panel', ['together/comparison.json'], simultaneous);
  study('timing-panel', ['timings.json'], onlineTimings);
  study('csv-panel', ['csv-scale.json', 'csv-selected.json'], csvScale);
  study('wait-panel', ['waits.json', 'waits-long.json', 'waits-burst.json', 'bursts.json'],
    (short, long, heavy, burst) => compareTrials({short, long, heavy, burst}));

  function reveal() {
    const target = el(location.hash.slice(1));
    if (!target) return;
    const container = target.closest('[data-study]');
    if (container?.hidden && container.closest('#replay')) {
      el('feed').value = 'traffic';
      el('feed').dispatchEvent(new Event('change'));
    }
    for (let node = target; node; node = node.parentElement) {
      if (node instanceof HTMLDetailsElement) node.open = true;
    }
    // A nested target like #match-panel has no layout box until its parent
    // enters the viewport and loads the paired windows.
    const anchor = container && container.dataset.study !== 'ready' ? container : target;
    anchor.scrollIntoView({behavior:'instant'});
  }
  window.addEventListener('hashchange', reveal);
  reveal();
}

function recordingStatus(meta, reports) {
  const range = meta.first_ms != null
    ? `first to last receipt ${stamp(meta.first_ms)} to ${stamp(meta.last_ms)} UTC`
    : `${meta.resumed ? 'estimated start ' : ''}${stamp(meta.start_ms)} to ${stamp(meta.end_ms)} UTC`;
  const skipped = reports.reduce((sum, r) => sum + r.skipped, 0);
  const restart = meta.resumed ? ` Recorder restarted after minute ${meta.resumed.through_minute}.` : '';
  const gaps = skipped ? ` ${number(skipped)} scheduled polls skipped; no backfill.` : '';
  text('status', `${meta.minutes} scheduled minutes · ${number(meta.polls)} polls · ${range}.${restart}${gaps}`);
}

async function main() {
  if (el('recording')) {
    const data = JSON.parse(el('recording').textContent);
    const renderers = [replay(data.reports, data.timeline), drift(data.shift)];
    window.addEventListener('resize', () => renderers.forEach(draw => draw()));
    recordingStatus(data, data.reports);
    const w = data.load;
    if (w) {
      const p99 = w.worst_window_p99_ns;
      const tail = p99.update == null ? 'No completed calls.' : `Worst window p99: prediction ${number(p99.predict/1000, 3)} µs, update ${number(p99.update/1000, 3)} µs, scheduled response ${number(p99.response/1e6, 3)} ms.`;
      text('snapshot-load', `Separate synthetic load · ${w.windows} complete windows · ${number(w.rows_per_second, 2)} rows/s · ${number(w.late)} late · ${number(w.dropped)} dropped · ${mib(w.peak_bytes)} MiB peak sampled RSS. ${tail} These are partial measurements.`);
    }
    document.body.dataset.ready = 'true';
    return;
  }
  const [meta, reports, timeline] = await Promise.all([
    'capture/manifest.json', 'capture/report.json', 'timeline.json'
  ].map(load));
  window.addEventListener('resize', replay(reports, timeline));
  recordingStatus(meta, reports);
  document.body.dataset.ready = 'true';
  optionalStudies(reports);
}

main().catch(error => {
  text('status', `Could not load the recorded experiment: ${error.message}. The files are linked below.`);
  document.body.dataset.ready = 'false';
});
