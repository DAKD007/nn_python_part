"""Turn the comparison statistics into one self-contained, interactive HTML page.

heatmap_comparison.py fills a StatsCollector with the same numbers it writes into
stats.txt; write_dashboard() renders them as a page where you pick a metric and
see every controller's value for it side by side.

The page needs no network access and no local server - open the .html file.
"""

import json
import math
import os
from datetime import datetime

# the order the statistics coming out of series_stats() are displayed in
SERIES_STAT_ORDER = ['mean', 'median', 'rms', 'std', 'p95', 'p99', 'max', 'auc']


def _clean(value):
    """JSON has no NaN/inf: anything not finite becomes None and renders as a dash."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _plain(obj):
    """numpy scalars (window bounds, sample counts) come through as int64 / float64."""
    if hasattr(obj, 'item'):
        return obj.item()
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


class StatsCollector:
    """The numbers behind stats.txt, kept as data instead of formatted text.

    better='lower'      smaller wins (every error / effort metric)
    better='abs_lower'  closest to zero wins (signed biases)
    better='neutral'    no winner is marked (correlations, sample counts)
    """

    def __init__(self, title="Controller comparison", subtitle=""):
        self.title = title
        self.subtitle = subtitle
        self.meta = {}
        self.runs = []
        self.groups = []        # group names, in the order they first appear
        self.metrics = {}       # metric id -> {label, unit, better, stats, values, ...}
        self._run_index = {}

    def add_run(self, core, **info):
        self._run_index[core] = len(self.runs)
        self.runs.append({'core': core, 'notes': [], **info})

    def note(self, core, text):
        """A caveat about one run's data, shown next to it on the page."""
        self.runs[self._run_index[core]]['notes'].append(text)

    def metric(self, core, mid, values, *, group, label, unit='', better='lower',
               help=None, run_help=None, stats=None):
        """Record one metric for one run. 'values' is a stat->number dict or a bare number."""
        if isinstance(values, dict):
            keys = stats or [k for k in SERIES_STAT_ORDER if k in values] or list(values)
            vals = {k: _clean(values.get(k)) for k in keys}
        else:
            vals = {'value': _clean(values)}

        entry = self.metrics.get(mid)
        if entry is None:
            if group not in self.groups:
                self.groups.append(group)
            entry = self.metrics[mid] = {
                'id': mid, 'group': group, 'label': label, 'unit': unit,
                'better': better, 'help': help, 'stats': list(vals),
                'values': {}, 'runHelp': {},
            }
        for key in vals:
            if key not in entry['stats']:
                entry['stats'].append(key)

        entry['values'][core] = vals
        if run_help:
            entry['runHelp'][core] = run_help

    def to_json(self):
        groups = [{'name': name,
                   'metrics': [mid for mid, m in self.metrics.items() if m['group'] == name]}
                  for name in self.groups]
        return {'title': self.title, 'subtitle': self.subtitle, 'meta': self.meta,
                'runs': self.runs, 'groups': groups, 'metrics': self.metrics}


def write_dashboard(collector, path):
    collector.meta.setdefault('generated', datetime.now().strftime("%Y-%m-%d %H:%M"))
    payload = json.dumps(collector.to_json(), allow_nan=False, default=_plain)
    payload = payload.replace('<', '\\u003c')  # never close the script tag early
    # the title lands in <title>, the rest of the page is built through textContent
    safe_title = (collector.title.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))
    html = (TEMPLATE
            .replace('__TITLE__', safe_title)
            .replace('__DATA__', payload))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(html)
    return os.path.abspath(path)


# ==============================================================================
# THE PAGE
# ==============================================================================
TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --surface: #fcfcfb;
  --plane: #f3f3f0;
  --text: #0b0b0b;
  --text-2: #52514e;
  --muted: #898781;
  --grid: #e1e0d9;
  --axis: #c3c2b7;
  --border: rgba(11, 11, 11, 0.10);
  --track: rgba(11, 11, 11, 0.05);
  --hover: rgba(11, 11, 11, 0.04);
  --sel: rgba(42, 120, 214, 0.12);
  --good: #006300;
  --bad: #d03b3b;
  --warn: #fab219;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface: #1a1a19; --plane: #0d0d0d; --text: #ffffff; --text-2: #c3c2b7;
    --muted: #898781; --grid: #2c2c2a; --axis: #383835;
    --border: rgba(255, 255, 255, 0.10); --track: rgba(255, 255, 255, 0.07);
    --hover: rgba(255, 255, 255, 0.06); --sel: rgba(57, 135, 229, 0.20);
    --good: #0ca30c; --bad: #e66767;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #1a1a19; --plane: #0d0d0d; --text: #ffffff; --text-2: #c3c2b7;
  --muted: #898781; --grid: #2c2c2a; --axis: #383835;
  --border: rgba(255, 255, 255, 0.10); --track: rgba(255, 255, 255, 0.07);
  --hover: rgba(255, 255, 255, 0.06); --sel: rgba(57, 135, 229, 0.20);
  --good: #0ca30c; --bad: #e66767;
}

/* every coloured mark carries both steps inline and picks one here */
.tone { --c: var(--cl); }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) .tone { --c: var(--cd); } }
:root[data-theme="dark"] .tone { --c: var(--cd); }

* { box-sizing: border-box; }
body {
  margin: 0; background: var(--plane); color: var(--text);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
  -webkit-font-smoothing: antialiased;
}
h1, h2, h3 { margin: 0; font-weight: 600; }
button { font: inherit; color: inherit; }

.wrap { max-width: 1500px; margin: 0 auto; padding: 20px 22px 56px; }

/* ---------- header ---------- */
.topbar { display: flex; align-items: flex-start; gap: 16px; margin-bottom: 18px; }
.topbar h1 { font-size: 20px; letter-spacing: -0.01em; }
.sub { margin: 4px 0 0; color: var(--text-2); font-size: 13px; }
.spacer { flex: 1; }
.ghost {
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 7px 12px; cursor: pointer; white-space: nowrap;
}
.ghost:hover { background: var(--hover); }

/* ---------- run strip (doubles as the legend) ---------- */
.runs { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }
.run-card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 10px 14px; min-width: 190px; display: flex; gap: 10px; align-items: flex-start;
}
.dot { width: 10px; height: 10px; border-radius: 3px; background: var(--c); margin-top: 5px; flex: none; }
.run-name { font-weight: 600; }
.run-meta { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
.tag {
  font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em;
  border: 1px solid var(--border); border-radius: 999px; padding: 1px 7px;
  color: var(--text-2); margin-left: 6px; vertical-align: 1px;
}

/* ---------- tabs ---------- */
.tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--border); margin-bottom: 16px; }
.tab {
  background: none; border: 0; border-bottom: 2px solid transparent; cursor: pointer;
  padding: 9px 14px; color: var(--text-2); margin-bottom: -1px;
}
.tab:hover { color: var(--text); }
.tab[aria-selected="true"] { color: var(--text); border-bottom-color: var(--text); font-weight: 600; }

/* ---------- compare view ---------- */
.view[hidden] { display: none; }
.compare { display: grid; grid-template-columns: 268px minmax(0, 1fr); gap: 18px; align-items: start; }
.sidebar {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 12px; position: sticky; top: 14px; max-height: calc(100vh - 40px);
  display: flex; flex-direction: column; gap: 10px;
}
#search {
  width: 100%; padding: 8px 10px; border-radius: 8px; font: inherit;
  border: 1px solid var(--border); background: var(--plane); color: var(--text);
}
.metric-list { overflow-y: auto; margin: 0 -4px; padding: 0 4px; }
.group-head {
  font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted);
  padding: 12px 8px 4px;
}
.metric-btn {
  display: block; width: 100%; text-align: left; background: none; border: 0;
  border-radius: 8px; padding: 6px 9px; cursor: pointer; color: var(--text-2);
}
.metric-btn:hover { background: var(--hover); color: var(--text); }
.metric-btn[aria-selected="true"] { background: var(--sel); color: var(--text); font-weight: 600; }
.empty { color: var(--muted); padding: 10px 8px; }

.panel {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 20px 22px 22px; min-width: 0;
}
.panel h2 { font-size: 18px; }
.panel-head { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.unit { color: var(--muted); font-size: 13px; font-weight: 400; }
.help { color: var(--text-2); font-size: 13px; margin: 8px 0 0; max-width: 68ch; }
.help-run { color: var(--muted); font-size: 12px; margin: 3px 0 0; }

.chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 16px 0 6px; }
.chip {
  background: var(--plane); border: 1px solid var(--border); border-radius: 999px;
  padding: 5px 12px; cursor: pointer; color: var(--text-2); font-size: 13px;
}
.chip:hover { background: var(--hover); color: var(--text); }
.chip[aria-selected="true"] { background: var(--text); color: var(--surface); border-color: var(--text); font-weight: 600; }
.chips-label { font-size: 12px; color: var(--muted); align-self: center; margin-right: 4px; }

.block-title {
  font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted);
  margin: 26px 0 10px;
}

/* ---------- bars ---------- */
.chart { display: grid; grid-template-columns: minmax(64px, max-content) minmax(0, 1fr) max-content max-content; gap: 6px 12px; align-items: center; }
.row-label { color: var(--text-2); display: flex; align-items: center; gap: 8px; min-width: 0; }
.row-label .dot { margin: 0; }
.row-label span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.track {
  position: relative; height: 26px; border-radius: 3px; background:
    repeating-linear-gradient(to right, var(--grid) 0 1px, transparent 1px 25%),
    var(--track);
  border-left: 1px solid var(--axis);
}
.track.thin { height: 13px; }
.bar {
  position: absolute; top: 2px; bottom: 2px; background: var(--c);
  border-radius: 0 4px 4px 0; min-width: 2px;
}
.bar.neg { border-radius: 4px 0 0 4px; }
.bar:hover, .bar:focus-visible { filter: brightness(1.12); outline: none; }
.row-value { font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }
.row-delta { font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; font-size: 12.5px; color: var(--muted); min-width: 76px; }
.row-delta.good { color: var(--good); }
.row-delta.bad { color: var(--bad); }
.best { font-size: 11px; color: var(--good); font-weight: 600; letter-spacing: 0.03em; }

.axis { grid-column: 2; position: relative; height: 18px; color: var(--muted); font-size: 11px;
        font-variant-numeric: tabular-nums; border-top: 1px solid var(--axis); margin-top: 2px; }
.axis span { position: absolute; top: 3px; transform: translateX(-50%); }
.axis span:first-child { transform: none; }
.axis span:last-child { transform: translateX(-100%); }
.stat-head { grid-column: 1 / -1; color: var(--text-2); font-size: 12.5px; margin-top: 12px; }
.stat-head:first-child { margin-top: 0; }

/* ---------- tables ---------- */
.scroll-x { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 7px 12px; border-bottom: 1px solid var(--border); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead th { color: var(--muted); font-weight: 500; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }
tbody tr:hover { background: var(--hover); }
td.win { font-weight: 600; }
.cell-delta { display: block; font-size: 11.5px; color: var(--muted); }
.cell-delta.good { color: var(--good); }
.cell-delta.bad { color: var(--bad); }
.th-run { display: inline-flex; align-items: center; gap: 7px; }
.sc-group td { background: var(--plane); color: var(--muted); font-size: 11px;
               text-transform: uppercase; letter-spacing: 0.06em; }
.sc-row td:first-child { cursor: pointer; }
.sc-row td:first-child:hover { text-decoration: underline; }
details { margin-top: 26px; }
summary { cursor: pointer; color: var(--text-2); font-size: 13px; }
.notes { margin: 10px 0 0; padding-left: 18px; color: var(--text-2); font-size: 13px; }
.notes li { margin: 4px 0; }

/* ---------- tooltip ---------- */
#tip {
  position: fixed; z-index: 50; pointer-events: none; opacity: 0; transition: opacity .1s;
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 8px 11px; box-shadow: 0 6px 20px rgba(0, 0, 0, 0.16); max-width: 280px;
}
#tip .tip-val { font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
#tip .tip-sub { color: var(--text-2); font-size: 12px; display: flex; align-items: center; gap: 7px; }
#tip .key { width: 14px; height: 2px; border-radius: 2px; background: var(--c); flex: none; }

@media (max-width: 860px) {
  .compare { grid-template-columns: 1fr; }
  .sidebar { position: static; max-height: 300px; }
}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div>
      <h1 id="title"></h1>
      <p class="sub" id="subtitle"></p>
    </div>
    <div class="spacer"></div>
    <button class="ghost" id="theme" type="button">Dark mode</button>
  </header>

  <section class="runs" id="runs"></section>

  <nav class="tabs" role="tablist">
    <button class="tab" role="tab" data-tab="compare" aria-selected="true">Compare one metric</button>
    <button class="tab" role="tab" data-tab="scorecard" aria-selected="false">Scorecard (all metrics)</button>
  </nav>

  <section class="view compare" id="view-compare">
    <aside class="sidebar">
      <input id="search" type="search" placeholder="Filter metrics..." autocomplete="off">
      <div class="metric-list" id="metric-list"></div>
    </aside>
    <div class="panel" id="detail"></div>
  </section>

  <section class="view" id="view-scorecard" hidden>
    <div class="panel">
      <div class="panel-head">
        <h2>Scorecard</h2>
        <span class="unit" id="sc-note"></span>
      </div>
      <p class="help">One headline number per metric. Click a metric name to open it in
        <strong>Compare one metric</strong> with every statistic and a chart.</p>
      <div class="scroll-x"><table id="sc-table"></table></div>
      <div id="sc-notes"></div>
    </div>
  </section>
</div>

<div id="tip" role="tooltip"></div>

<script id="payload" type="application/json">__DATA__</script>
<script>
(function () {
"use strict";

var DATA = JSON.parse(document.getElementById('payload').textContent);
var RUNS = DATA.runs;
var BASE = RUNS.filter(function (r) { return r.baseline; })[0] || RUNS[0];

// statistic key -> how it is labelled, and whether it shares the metric's unit
// (AUC and variance do not, so they stay out of the shared-scale chart)
var STATS = {
  mean:     { label: 'mean',       scale: true },
  median:   { label: 'median',     scale: true },
  rms:      { label: 'RMS',        scale: true },
  std:      { label: 'std',        scale: true },
  p95:      { label: 'p95',        scale: true },
  p99:      { label: 'p99',        scale: true },
  max:      { label: 'max',        scale: true },
  auc:      { label: 'AUC',        scale: false, suffix: '·s' },
  mean_abs: { label: 'mean |·|', scale: true },
  max_abs:  { label: 'max |·|',  scale: true },
  top10:    { label: 'top-10 avg', scale: true },
  'var':    { label: 'variance',   scale: false, suffix: '²' },
  value:    { label: 'value',      scale: true }
};

var state = { tab: 'compare', metric: null, stat: 'mean', query: '' };

// ---------------------------------------------------------------- helpers
function el(tag, cls, text) {
  var n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  return n;
}
function tone(node, run) {
  node.classList.add('tone');
  node.style.setProperty('--cl', run.light);
  node.style.setProperty('--cd', run.dark);
  return node;
}
function statLabel(key) { return (STATS[key] || {}).label || key; }

function unitFor(metric, stat) {
  var meta = STATS[stat] || {};
  if (!metric.unit) return meta.suffix ? meta.suffix.replace('·', '') : '';
  return metric.unit + (meta.suffix || '');
}

// one decimal count per chart / per table row, taken from the largest value in it,
// so numbers sitting next to each other stay comparable digit by digit
function decimalsFor(peak) {
  var a = Math.abs(peak || 0);
  if (!isFinite(a) || a === 0) return 2;
  if (a >= 1000) return 1;
  if (a >= 100) return 2;
  if (a >= 1) return 3;
  return 4;
}
function peakOf(values) {
  var finite = values.filter(function (v) { return v !== null && v !== undefined && isFinite(v); });
  return finite.length ? Math.max.apply(null, finite.map(Math.abs)) : 0;
}
function fmt(v, d) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  if (d === undefined) d = decimalsFor(v);
  return v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
}
function withUnit(v, unit, d) {
  var s = fmt(v, d);
  return (unit && s !== '—') ? s + ' ' + unit : s;
}
function valueOf(metric, run, stat) {
  var row = metric.values[run.core];
  var v = row ? row[stat] : null;
  return (v === undefined) ? null : v;
}

// which run wins this metric+stat, by the metric's own idea of "better"
function winner(metric, stat) {
  if (metric.better === 'neutral') return null;
  var best = null, bestScore = Infinity;
  RUNS.forEach(function (run) {
    var v = valueOf(metric, run, stat);
    if (v === null) return;
    var score = (metric.better === 'abs_lower') ? Math.abs(v) : v;
    if (score < bestScore) { bestScore = score; best = run.core; }
  });
  return best;
}

// signed change against the baseline run, already interpreted as better/worse
function delta(metric, run, stat) {
  if (run.core === BASE.core || metric.better === 'neutral') return null;
  var v = valueOf(metric, run, stat), b = valueOf(metric, BASE, stat);
  if (v === null || b === null) return null;
  var va = (metric.better === 'abs_lower') ? Math.abs(v) : v;
  var ba = (metric.better === 'abs_lower') ? Math.abs(b) : b;
  var diff = va - ba;
  var pct = Math.abs(ba) > 1e-12 ? (diff / Math.abs(ba)) * 100 : null;
  return { diff: diff, pct: pct, better: diff < 0 };
}
function deltaNode(d, unit, cls, dec) {
  var node = el('span', cls || 'row-delta');
  if (!d) { node.textContent = ''; return node; }
  var mark = d.better ? '▼ ' : '▲ ';        // arrow, not colour alone
  if (Math.abs(d.diff) < 1e-12) { node.textContent = 'same'; return node; }
  node.textContent = mark + (d.pct === null ? withUnit(Math.abs(d.diff), unit, dec)
                                            : Math.abs(d.pct).toFixed(1) + '%');
  node.classList.add(d.better ? 'good' : 'bad');
  node.title = (d.better ? 'better than ' : 'worse than ') + BASE.core +
               ' by ' + withUnit(Math.abs(d.diff), unit, dec);
  return node;
}

// ---------------------------------------------------------------- tooltip
var tip = document.getElementById('tip');
function showTip(evt, run, lines) {
  tip.textContent = '';
  var val = el('div', 'tip-val', lines[0]);
  var sub = el('div', 'tip-sub');
  tone(sub, run);
  sub.appendChild(el('span', 'key'));
  sub.appendChild(el('span', null, lines[1]));
  tip.appendChild(val);
  tip.appendChild(sub);
  if (lines[2]) tip.appendChild(el('div', 'tip-sub', lines[2]));
  tip.style.opacity = '1';
  moveTip(evt);
}
function moveTip(evt) {
  var box = tip.getBoundingClientRect();
  var x = (evt.clientX || 0) + 14, y = (evt.clientY || 0) + 16;
  if (evt.type === 'focus') {
    var r = evt.target.getBoundingClientRect();
    x = r.right + 10; y = r.top - 4;
  }
  tip.style.left = Math.min(x, window.innerWidth - box.width - 8) + 'px';
  tip.style.top = Math.min(y, window.innerHeight - box.height - 8) + 'px';
}
function hideTip() { tip.style.opacity = '0'; }

// ---------------------------------------------------------------- bar chart
// rows: [{run, value}] on one scale; signed data gets a centred zero.
function scaleOf(rows) {
  var values = rows.map(function (r) { return r.value; })
                   .filter(function (v) { return v !== null && isFinite(v); });
  var peak = peakOf(values);
  return { scale: (peak > 0 ? peak : 1) * 1.06,
           signed: values.some(function (v) { return v < 0; }),
           decimals: decimalsFor(peak) };
}

function barRows(chart, rows, opts) {
  var scale = opts.scale, signed = opts.signed, dec = opts.decimals;

  rows.forEach(function (row) {
    var label = el('div', 'row-label');
    label.appendChild(tone(el('span', 'dot'), row.run));
    label.appendChild(el('span', null, row.run.core));
    chart.appendChild(label);

    var track = el('div', 'track' + (opts.thin ? ' thin' : ''));
    var v = row.value;
    if (v !== null && isFinite(v) && v !== 0) {   // an exact zero draws no mark at all
      var bar = tone(el('div', 'bar'), row.run);
      var frac = Math.abs(v) / scale * (signed ? 50 : 100);
      bar.style.width = Math.max(frac, 0.4) + '%';
      if (signed) {
        if (v < 0) { bar.classList.add('neg'); bar.style.right = '50%'; }
        else { bar.style.left = '50%'; }
      }
      bar.tabIndex = 0;
      bar.setAttribute('role', 'img');
      var d = opts.delta ? delta(opts.metric, row.run, row.stat || opts.stat) : null;
      var sub = row.run.core + (row.run.baseline ? ' (baseline)' : '');
      var extra = d ? (d.better ? 'better than ' : 'worse than ') + BASE.core + ': ' +
                      (d.pct === null ? '' : (d.diff < 0 ? '' : '+') + d.pct.toFixed(1) + '%  ') +
                      (d.diff < 0 ? '' : '+') + withUnit(d.diff, opts.unit, dec) : '';
      var label3 = (opts.caption ? opts.caption + ' · ' : '') + sub;
      bar.setAttribute('aria-label', label3 + ': ' + withUnit(v, opts.unit, dec));
      ['mouseenter', 'focus'].forEach(function (ev) {
        bar.addEventListener(ev, function (e) { showTip(e, row.run, [withUnit(v, opts.unit, dec), label3, extra]); });
      });
      bar.addEventListener('mousemove', moveTip);
      ['mouseleave', 'blur'].forEach(function (ev) { bar.addEventListener(ev, hideTip); });
      track.appendChild(bar);
    }
    chart.appendChild(track);

    var valueCell = el('div', 'row-value', withUnit(v, opts.unit, dec));
    if (opts.winner === row.run.core && rows.length > 1) {
      valueCell.appendChild(el('span', 'best', '  ✓ best'));
    }
    chart.appendChild(valueCell);
    chart.appendChild(opts.delta ? deltaNode(delta(opts.metric, row.run, row.stat || opts.stat), opts.unit, null, dec)
                                 : el('div', 'row-delta'));
  });
  return chart;
}

// five solid ticks, aligned with the hairlines drawn inside every track
function barAxis(chart, scale, signed, dec) {
  var axis = el('div', 'axis');
  for (var i = 0; i <= 4; i++) {
    var t = signed ? (-scale + (scale * 2) * (i / 4)) : scale * (i / 4);
    var span = el('span', null, fmt(t, dec));
    span.style.left = (i * 25) + '%';
    if (i === 4) { span.style.left = 'auto'; span.style.right = '0'; }
    axis.appendChild(span);
  }
  chart.appendChild(axis);
  return chart;
}

function barChart(rows, opts) {
  var geom = scaleOf(rows);
  opts.scale = geom.scale;
  opts.signed = geom.signed;
  opts.decimals = geom.decimals;
  var chart = barRows(el('div', 'chart'), rows, opts);
  return barAxis(chart, geom.scale, geom.signed, geom.decimals);
}

// ---------------------------------------------------------------- detail view
function renderDetail() {
  var panel = document.getElementById('detail');
  panel.textContent = '';
  var metric = DATA.metrics[state.metric];
  if (!metric) { panel.appendChild(el('p', 'empty', 'Pick a metric on the left.')); return; }
  if (metric.stats.indexOf(state.stat) === -1) state.stat = metric.stats[0];

  var head = el('div', 'panel-head');
  head.appendChild(el('h2', null, metric.label));
  head.appendChild(el('span', 'unit', (metric.unit ? '[' + metric.unit + ']  ' : '') + metric.group));
  panel.appendChild(head);

  if (metric.help) panel.appendChild(el('p', 'help', metric.help));
  RUNS.forEach(function (run) {
    var h = metric.runHelp && metric.runHelp[run.core];
    if (h) panel.appendChild(el('p', 'help-run', run.core + ': ' + h));
  });

  // statistic picker
  if (metric.stats.length > 1) {
    var chips = el('div', 'chips');
    chips.appendChild(el('span', 'chips-label', 'Statistic:'));
    metric.stats.forEach(function (key) {
      var chip = el('button', 'chip', statLabel(key));
      chip.type = 'button';
      chip.setAttribute('aria-selected', key === state.stat ? 'true' : 'false');
      chip.addEventListener('click', function () { state.stat = key; renderDetail(); });
      chips.appendChild(chip);
    });
    panel.appendChild(chips);
  }

  var unit = unitFor(metric, state.stat);
  var betterText = metric.better === 'neutral' ? 'no winner marked'
                 : metric.better === 'abs_lower' ? 'closest to zero is best' : 'lower is better';
  panel.appendChild(el('div', 'block-title',
    statLabel(state.stat) + ' · ' + betterText +
    (RUNS.length > 1 && metric.better !== 'neutral' ? ' · change vs ' + BASE.core : '')));
  panel.appendChild(barChart(RUNS.map(function (run) {
    return { run: run, value: valueOf(metric, run, state.stat) };
  }), { unit: unit, metric: metric, stat: state.stat, delta: RUNS.length > 1,
        winner: winner(metric, state.stat), caption: metric.label + ' ' + statLabel(state.stat) }));

  // every same-unit statistic on one shared scale
  var shared = metric.stats.filter(function (k) { return (STATS[k] || {}).scale; });
  if (shared.length > 1) {
    panel.appendChild(el('div', 'block-title', 'All statistics, one shared scale'));
    var all = el('div', 'chart');
    var every = [];
    shared.forEach(function (key) {
      RUNS.forEach(function (run) { every.push({ run: run, value: valueOf(metric, run, key) }); });
    });
    var geom = scaleOf(every);           // one scale for the whole block, so the groups compare
    shared.forEach(function (key) {
      all.appendChild(el('div', 'stat-head', statLabel(key)));
      barRows(all, RUNS.map(function (run) {
        return { run: run, value: valueOf(metric, run, key), stat: key };
      }), { unit: unit, metric: metric, stat: key, thin: true, delta: false,
            winner: winner(metric, key), caption: metric.label + ' ' + statLabel(key),
            scale: geom.scale, signed: geom.signed, decimals: geom.decimals });
    });
    barAxis(all, geom.scale, geom.signed, geom.decimals);
    panel.appendChild(all);
  }

  // table view - the same numbers without any colour coding
  panel.appendChild(el('div', 'block-title', 'Table view'));
  var wrapper = el('div', 'scroll-x');
  var table = el('table');
  var thead = el('thead'), hrow = el('tr');
  hrow.appendChild(el('th', null, 'Statistic'));
  RUNS.forEach(function (run) {
    var th = el('th');
    var span = el('span', 'th-run');
    span.appendChild(tone(el('span', 'dot'), run));
    span.appendChild(el('span', null, run.core + (run.baseline ? ' (base)' : '')));
    th.appendChild(span);
    hrow.appendChild(th);
  });
  thead.appendChild(hrow); table.appendChild(thead);

  var tbody = el('tbody');
  metric.stats.forEach(function (key) {
    var tr = el('tr');
    tr.appendChild(el('td', null, statLabel(key) + (unitFor(metric, key) ? ' [' + unitFor(metric, key) + ']' : '')));
    var win = winner(metric, key);
    var dec = decimalsFor(peakOf(RUNS.map(function (run) { return valueOf(metric, run, key); })));
    RUNS.forEach(function (run) {
      var td = el('td', run.core === win && RUNS.length > 1 ? 'win' : null);
      td.appendChild(document.createTextNode(
        (run.core === win && RUNS.length > 1 ? '✓ ' : '') + fmt(valueOf(metric, run, key), dec)));
      var d = delta(metric, run, key);
      if (d) td.appendChild(deltaNode(d, unitFor(metric, key), 'cell-delta', dec));
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  wrapper.appendChild(table);
  panel.appendChild(wrapper);
}

// ---------------------------------------------------------------- metric list
function headlineStat(metric) {
  var order = ['mean', 'value', 'mean_abs', 'median'];
  for (var i = 0; i < order.length; i++) {
    if (metric.stats.indexOf(order[i]) !== -1) return order[i];
  }
  return metric.stats[0];
}

function renderList() {
  var list = document.getElementById('metric-list');
  list.textContent = '';
  var query = state.query.trim().toLowerCase();
  var shown = 0;

  DATA.groups.forEach(function (group) {
    var hits = group.metrics.filter(function (mid) {
      var m = DATA.metrics[mid];
      return !query || (m.label + ' ' + m.group).toLowerCase().indexOf(query) !== -1;
    });
    if (!hits.length) return;
    list.appendChild(el('div', 'group-head', group.name));
    hits.forEach(function (mid) {
      shown++;
      var btn = el('button', 'metric-btn', DATA.metrics[mid].label);
      btn.type = 'button';
      btn.dataset.mid = mid;
      btn.setAttribute('aria-selected', mid === state.metric ? 'true' : 'false');
      btn.addEventListener('click', function () { select(mid); });
      list.appendChild(btn);
    });
  });
  if (!shown) list.appendChild(el('div', 'empty', 'No metric matches that filter.'));
}

function select(mid) {
  state.metric = mid;
  renderList();
  renderDetail();
  var active = document.querySelector('.metric-btn[aria-selected="true"]');
  if (active) active.scrollIntoView({ block: 'nearest' });
}

// ---------------------------------------------------------------- scorecard
function renderScorecard() {
  var table = document.getElementById('sc-table');
  table.textContent = '';
  var thead = el('thead'), hrow = el('tr');
  hrow.appendChild(el('th', null, 'Metric'));
  RUNS.forEach(function (run) {
    var th = el('th');
    var span = el('span', 'th-run');
    span.appendChild(tone(el('span', 'dot'), run));
    span.appendChild(el('span', null, run.core + (run.baseline ? ' (base)' : '')));
    th.appendChild(span);
    hrow.appendChild(th);
  });
  thead.appendChild(hrow); table.appendChild(thead);

  var tbody = el('tbody');
  DATA.groups.forEach(function (group) {
    var gr = el('tr', 'sc-group');
    var gtd = el('td', null, group.name);
    gtd.colSpan = RUNS.length + 1;
    gr.appendChild(gtd);
    tbody.appendChild(gr);

    group.metrics.forEach(function (mid) {
      var metric = DATA.metrics[mid];
      var stat = headlineStat(metric);
      var unit = unitFor(metric, stat);
      var tr = el('tr', 'sc-row');
      var name = el('td', null, metric.label +
        (metric.stats.length > 1 || stat !== 'value' ? '  (' + statLabel(stat) + ')' : '') +
        (unit ? '  [' + unit + ']' : ''));
      name.addEventListener('click', function () {
        state.stat = stat; setTab('compare'); select(mid);
      });
      tr.appendChild(name);
      var win = winner(metric, stat);
      var dec = decimalsFor(peakOf(RUNS.map(function (run) { return valueOf(metric, run, stat); })));
      RUNS.forEach(function (run) {
        var td = el('td', run.core === win && RUNS.length > 1 ? 'win' : null);
        td.appendChild(document.createTextNode(
          (run.core === win && RUNS.length > 1 ? '✓ ' : '') + fmt(valueOf(metric, run, stat), dec)));
        var d = delta(metric, run, stat);
        if (d) td.appendChild(deltaNode(d, unit, 'cell-delta', dec));
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  });
  table.appendChild(tbody);

  var notes = document.getElementById('sc-notes');
  notes.textContent = '';
  var any = RUNS.some(function (r) { return r.notes.length; });
  if (any) {
    var det = el('details');
    det.open = true;
    det.appendChild(el('summary', null, 'Notes & caveats'));
    var ul = el('ul', 'notes');
    RUNS.forEach(function (run) {
      run.notes.forEach(function (text) { ul.appendChild(el('li', null, run.core + ': ' + text)); });
    });
    det.appendChild(ul);
    notes.appendChild(det);
  }
  document.getElementById('sc-note').textContent =
    RUNS.length > 1 ? 'change shown against ' + BASE.core : '';
}

// ---------------------------------------------------------------- chrome
function renderRuns() {
  var strip = document.getElementById('runs');
  strip.textContent = '';
  RUNS.forEach(function (run) {
    var card = el('div', 'run-card');
    card.appendChild(tone(el('span', 'dot'), run));
    var body = el('div');
    var name = el('div', 'run-name', run.core);
    if (run.baseline) name.appendChild(el('span', 'tag', 'baseline'));
    body.appendChild(name);
    if (run.file) body.appendChild(el('div', 'run-meta', run.file));
    if (run.samples) {
      body.appendChild(el('div', 'run-meta',
        run.samples + ' samples · ' + run.seconds.toFixed(2) + ' s · steps ' +
        run.start + '-' + run.end + ' of ' + run.total));
    }
    card.appendChild(body);
    strip.appendChild(card);
  });
}

function setTab(tab) {
  state.tab = tab;
  document.querySelectorAll('.tab').forEach(function (btn) {
    btn.setAttribute('aria-selected', btn.dataset.tab === tab ? 'true' : 'false');
  });
  document.getElementById('view-compare').hidden = (tab !== 'compare');
  document.getElementById('view-scorecard').hidden = (tab !== 'scorecard');
}

function applyTheme(mode) {
  document.documentElement.setAttribute('data-theme', mode);
  document.getElementById('theme').textContent = mode === 'dark' ? 'Light mode' : 'Dark mode';
  try { localStorage.setItem('cmp-theme', mode); } catch (e) {}
}

// ---------------------------------------------------------------- boot
document.getElementById('title').textContent = DATA.title;
document.getElementById('subtitle').textContent = DATA.subtitle;
document.title = DATA.title;

renderRuns();
renderScorecard();
state.metric = DATA.groups.length ? DATA.groups[0].metrics[0] : null;
if (state.metric) state.stat = headlineStat(DATA.metrics[state.metric]);
renderList();
renderDetail();

document.querySelectorAll('.tab').forEach(function (btn) {
  btn.addEventListener('click', function () { setTab(btn.dataset.tab); });
});
document.getElementById('search').addEventListener('input', function (e) {
  state.query = e.target.value;
  renderList();
});
document.getElementById('metric-list').addEventListener('keydown', function (e) {
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  e.preventDefault();
  var items = Array.prototype.slice.call(document.querySelectorAll('.metric-btn'));
  var at = items.map(function (b) { return b.dataset.mid; }).indexOf(state.metric);
  var next = items[Math.min(items.length - 1, Math.max(0, at + (e.key === 'ArrowDown' ? 1 : -1)))];
  if (next) { select(next.dataset.mid); next.focus(); }
});
var stored = null;
try { stored = localStorage.getItem('cmp-theme'); } catch (e) {}
if (stored) applyTheme(stored);
else document.getElementById('theme').textContent =
  window.matchMedia('(prefers-color-scheme: dark)').matches ? 'Light mode' : 'Dark mode';
document.getElementById('theme').addEventListener('click', function () {
  var dark = document.documentElement.getAttribute('data-theme') === 'dark' ||
             (!document.documentElement.getAttribute('data-theme') &&
              window.matchMedia('(prefers-color-scheme: dark)').matches);
  applyTheme(dark ? 'light' : 'dark');
});
window.addEventListener('scroll', hideTip, true);
})();
</script>
</body>
</html>
"""
