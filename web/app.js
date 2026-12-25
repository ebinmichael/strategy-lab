const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = (v, d = 2) => v == null ? '-' : v.toLocaleString('en-IN', {maximumFractionDigits: d, minimumFractionDigits: d});
const pct = (v, d = 1) => v == null ? '-' : (v > 0 ? '+' : '') + num(v, d) + '%';
const signed = (v, d) => v == null ? '-' : `<span class="${v > 0 ? 'up' : v < 0 ? 'down' : ''}">${pct(v, d)}</span>`;
const tile = (label, value) => `<div class="tile"><span>${label}</span><b>${value}</b></div>`;
const showDay = iso => new Date(iso.slice(0, 10) + 'T00:00:00').toLocaleDateString('en-GB', {day: 'numeric', month: 'short', year: 'numeric'});
const api = async path => {
  const r = await fetch(path);
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || 'Request failed');
  return body;
};

const HUES = {'Breakouts': 222, 'Trend following': 262, 'Pullbacks': 190, 'Mean reversion': 292, 'Momentum': 12, 'Volume': 158,
  'Price action': 36, 'Smart money': 332, 'Calendar & events': 90, 'Opening range': 24, 'VWAP': 204, 'Pivots & levels': 245,
  'Gaps & intraday momentum': 350};
const hue = group => `--hue:${HUES[group] ?? 220}`;

let strategies = [], timeframes = [], chosen = new Set(), stock = null, symbol = null,
    tf = '1d', span = null, period = 'all', results = new Map(), source = null, runOptions = null,
    sortKey = 'id', sortDir = 1, range = 1, selected = null, costTouched = false,
    styleFilter = 'all', groupFilter = new Set(), loadToken = 0, spanToken = 0, detailToken = 0;

const frameInfo = () => timeframes.find(t => t.key === tf) || {label: 'Daily', intraday: false, history: ''};

/* ---------- charts ---------- */
function niceTicks(min, max, count = 5) {
  const step0 = (max - min) / count || 1, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}
function frame(el, height, min, max, fmt) {
  const w = Math.max(el.clientWidth, 320), pad = {l: 66, r: 10, t: 8, b: 22};
  const y = v => pad.t + (height - pad.t - pad.b) * (1 - (v - min) / (max - min || 1));
  const grid = niceTicks(min, max).map(v =>
    `<line x1="${pad.l}" x2="${w - pad.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${pad.l - 8}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join('');
  return {w, pad, y, grid};
}
function lineChart(el, dates, series, {height = 260, fmt = v => num(v, 0), markers = []} = {}) {
  const values = series.flatMap(s => s.values).filter(v => v != null);
  if (!values.length) { el.innerHTML = ''; return; }
  let min = Math.min(...values), max = Math.max(...values);
  const gap = (max - min) * .05 || 1; min -= gap; max += gap;
  const {w, pad, y, grid} = frame(el, height, min, max, fmt);
  const n = dates.length, x = i => pad.l + (w - pad.l - pad.r) * (n < 2 ? .5 : i / (n - 1));
  const paths = series.map(s => {
    let d = '', pen = false;
    s.values.forEach((v, i) => { if (v == null) { pen = false; return; } d += (pen ? 'L' : 'M') + x(i).toFixed(1) + ',' + y(v).toFixed(1); pen = true; });
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`;
  }).join('');
  const at = new Map(dates.map((d, i) => [d, i]));
  const marks = markers.map(m => {
    const i = at.get(m.date); if (i == null) return '';
    const cx = x(i), cy = y(m.price), buy = m.type === 'buy';
    const pts = buy ? `${cx},${cy + 4} ${cx - 5},${cy + 13} ${cx + 5},${cy + 13}` : `${cx},${cy - 4} ${cx - 5},${cy - 13} ${cx + 5},${cy - 13}`;
    return `<polygon points="${pts}" fill="${buy ? 'var(--s3)' : 'var(--s2)'}" stroke="var(--card)"/>`;
  }).join('');
  const labels = [0, .25, .5, .75, 1].map(f => {
    const i = Math.round(f * (n - 1));
    return `<text x="${x(i)}" y="${height - 6}" text-anchor="${f === 0 ? 'start' : f === 1 ? 'end' : 'middle'}">${dates[i]}</text>`;
  }).join('');
  el.innerHTML = `<svg viewBox="0 0 ${w} ${height}" height="${height}">${grid}${paths}${marks}${labels}<line class="cross" y1="${pad.t}" y2="${height - pad.b}" stroke="var(--axis)" visibility="hidden"/></svg><div class="tip hidden"></div>`;
  const svg = el.firstChild, tip = el.lastChild, cross = svg.querySelector('.cross');
  svg.onmousemove = e => {
    const box = svg.getBoundingClientRect(), px = (e.clientX - box.left) * w / box.width;
    const i = Math.max(0, Math.min(n - 1, Math.round((px - pad.l) / (w - pad.l - pad.r) * (n - 1))));
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
    const trades = markers.filter(m => m.date === dates[i]).map(m => `<div><b>${m.type === 'buy' ? 'Buy' : 'Sell'}</b> at ${num(m.price)}</div>`).join('');
    tip.innerHTML = `<b>${dates[i]}</b>` + series.map(s => `<div><i class="key" style="background:${s.color}"></i>${s.name}: ${s.values[i] == null ? '-' : fmt(s.values[i])}</div>`).join('') + trades;
    tip.classList.remove('hidden');
    const left = x(i) * box.width / w;
    tip.style.left = (left > box.width / 2 ? left - tip.offsetWidth - 12 : left + 12) + 'px';
    tip.style.top = '10px';
  };
  svg.onmouseleave = () => { tip.classList.add('hidden'); cross.setAttribute('visibility', 'hidden'); };
}
function barChart(el, rows, height = 150) {
  const max = Math.max(1, ...rows.map(r => r.signals));
  const {w, pad, y, grid} = frame(el, height, 0, max, v => Number.isInteger(v) ? v : '');
  const slot = (w - pad.l - pad.r) / rows.length, bw = Math.max(2, Math.min(24, slot - 2));
  const bars = rows.map((r, i) => {
    const bx = pad.l + i * slot + (slot - bw) / 2, top = y(r.signals), base = y(0), rad = Math.min(4, bw / 2, base - top);
    const shape = r.signals ? `<path d="M${bx},${base}V${top + rad}Q${bx},${top} ${bx + rad},${top}H${bx + bw - rad}Q${bx + bw},${top} ${bx + bw},${top + rad}V${base}Z" fill="var(--s1)"/>` : '';
    return shape + `<rect data-i="${i}" x="${pad.l + i * slot}" y="${pad.t}" width="${slot}" height="${base - pad.t}" fill="transparent"/>`;
  }).join('');
  const step = Math.ceil(rows.length / Math.max(2, Math.floor(w / 110)));
  const labels = rows.map((r, i) => i % step ? '' : `<text x="${pad.l + i * slot + slot / 2}" y="${height - 6}" text-anchor="middle">${r.label}</text>`).join('');
  el.innerHTML = `<svg viewBox="0 0 ${w} ${height}" height="${height}">${grid}${bars}${labels}</svg><div class="tip hidden"></div>`;
  const svg = el.firstChild, tip = el.lastChild;
  svg.onmousemove = e => {
    const i = e.target.dataset.i; if (i == null) return tip.classList.add('hidden');
    tip.innerHTML = `<b>${rows[i].label}</b><div>${rows[i].signals} signal${rows[i].signals === 1 ? '' : 's'}</div>`;
    tip.classList.remove('hidden');
    const box = el.getBoundingClientRect(), left = e.clientX - box.left;
    tip.style.left = (left > box.width / 2 ? left - tip.offsetWidth - 10 : left + 10) + 'px';
    tip.style.top = '6px';
  };
  svg.onmouseleave = () => tip.classList.add('hidden');
}

/* ---------- stock search ---------- */
// Well known large companies, listed first among the matches.
const POPULAR = new Map(('RELIANCE HDFCBANK ICICIBANK BHARTIARTL TCS SBIN INFY BAJFINANCE ITC LT HINDUNILVR SUNPHARMA MARUTI '
  + 'KOTAKBANK AXISBANK M&M HCLTECH NTPC TITAN ULTRACEMCO ONGC BEL ADANIPORTS ADANIENT WIPRO POWERGRID JSWSTEEL TATASTEEL '
  + 'COALINDIA ASIANPAINT NESTLEIND BAJAJFINSV BAJAJ-AUTO TECHM HINDALCO GRASIM ETERNAL TRENT CIPLA DRREDDY EICHERMOT '
  + 'SHRIRAMFIN JIOFIN INDIGO HDFCLIFE SBILIFE TATACONSUM APOLLOHOSP HEROMOTOCO TMPV VEDL DLF').split(' ').map((s, i) => [s, i]));
let listing = [], timer, found = [], pointer = 0, searchNo = 0;

/** Every NSE stock that fits what was typed: exact symbol, then well known ones, then the rest. */
function matchStocks(q) {
  const words = q.split(/\s+/), matches = [];
  for (const item of listing) {
    const {short, upper, parts} = item;
    let rank;
    if (short === q) rank = 0;
    else if (short.startsWith(q)) rank = 1;
    else if (upper.startsWith(q)) rank = 2;
    else if (words.every(w => short.startsWith(w) || parts.some(p => p.startsWith(w)))) rank = 3;
    else if (q.length >= 3 && (short.includes(q) || upper.includes(q))) rank = 4;
    else continue;
    // Stocks that start with what was typed come before ones where only a later word does.
    // From 3 letters on, a later word is clear enough ("bank") to count the same.
    const tier = rank === 0 ? 0 : rank < 3 || (rank === 3 && q.length >= 3) ? 1 : rank;
    matches.push({item, rank, tier, order: POPULAR.get(short) ?? 999});
  }
  return matches.sort((a, b) => a.tier - b.tier || a.order - b.order || a.rank - b.rank || a.item.short.localeCompare(b.item.short)).map(m => m.item);
}
const colorOf = text => [...text].reduce((a, c) => (a * 31 + c.charCodeAt(0)) % 360, 7);
function marked(text, q) {
  const upper = text.toUpperCase();
  let i = upper.indexOf(q);
  for (let at = i; at >= 0; at = upper.indexOf(q, at + 1)) {       // prefer the start of a word
    if (!at || !/[A-Z0-9]/.test(upper[at - 1])) { i = at; break; }
  }
  return i < 0 ? esc(text) : esc(text.slice(0, i)) + '<mark>' + esc(text.slice(i, i + q.length)) + '</mark>' + esc(text.slice(i + q.length));
}
function showSuggestions() {
  const q = $('q').value.trim().toUpperCase(), box = $('suggest');
  box.innerHTML = found.length
    ? `<div class="count">${found.length.toLocaleString('en-IN')} stock${found.length === 1 ? '' : 's'} for “${esc(q)}”</div>`
      + found.map((s, i) => `<div class="option ${i === pointer ? 'on' : ''}" data-s="${esc(s.symbol)}"><span class="avatar" style="--hue:${colorOf(s.short)}">${esc(s.short[0])}</span>`
        + `<span class="who"><b>${marked(s.short, q)}</b><small>${marked(s.name, q)}</small></span><span class="exchange">${s.symbol.endsWith('.BO') ? 'BSE' : 'NSE'}</span></div>`).join('')
    : '<div class="count">No NSE or BSE stock found</div>';
  box.classList.remove('hidden');
  box.scrollTop = 0;
}
function moveHighlight(step) {
  const box = $('suggest'), items = box.querySelectorAll('.option');
  if (!items.length) return;
  pointer = (pointer + step + items.length) % items.length;
  items.forEach((el, i) => el.classList.toggle('on', i === pointer));
  const el = items[pointer], head = box.firstElementChild.offsetHeight;
  if (el.offsetTop - head < box.scrollTop) box.scrollTop = el.offsetTop - head;
  else if (el.offsetTop + el.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = el.offsetTop + el.offsetHeight - box.clientHeight;
}
$('q').oninput = () => {
  clearTimeout(timer);
  const q = $('q').value.trim().toUpperCase(), token = ++searchNo;
  found = q && !q.includes('.') ? matchStocks(q) : [];
  pointer = 0;
  if (found.length) return showSuggestions();
  $('suggest').classList.add('hidden');
  if (q.length < 2) return;
  timer = setTimeout(async () => {       // not in the NSE list (a BSE stock, say): ask Yahoo
    try {
      const list = await api('/api/search?q=' + encodeURIComponent(q));
      if (token !== searchNo) return;
      found = list.map(s => ({symbol: s.symbol, name: s.name, short: s.symbol.replace(/\.(NS|BO)$/, '')}));
      showSuggestions();
    } catch (e) { $('stockStatus').textContent = e.message; }
  }, 250);
};
$('q').onfocus = () => $('q').select();
$('q').onkeydown = e => {
  const open = !$('suggest').classList.contains('hidden');
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault(); if (open) moveHighlight(e.key === 'ArrowDown' ? 1 : -1);
  } else if (e.key === 'Enter') {
    const typed = $('q').value.trim().toUpperCase();
    const pick = open && found[pointer] ? found[pointer].symbol : typed;
    if (pick) loadStock(pick);
  } else if (e.key === 'Escape') $('suggest').classList.add('hidden');
};
api('/api/symbols').then(rows => listing = rows.map(([short, name]) => {
  const upper = name.toUpperCase();
  return {symbol: short + '.NS', short, name, upper, parts: upper.split(/[^A-Z0-9&]+/)};
})).catch(() => {});       // without the list the box still searches through Yahoo
$('suggest').onclick = e => { const d = e.target.closest('[data-s]'); if (d) loadStock(d.dataset.s); };
document.addEventListener('click', e => { if (!e.target.closest('.search')) $('suggest').classList.add('hidden'); });

async function loadStock(sym) {
  clearTimeout(timer);
  searchNo++;
  const token = ++loadToken;
  $('suggest').classList.add('hidden');
  $('q').value = sym;
  $('stockStatus').textContent = 'Loading ' + sym + '...';
  try {
    const data = await api('/api/stock?symbol=' + encodeURIComponent(sym));
    if (token !== loadToken) return;
    if (source) source.close();
    stock = data; symbol = data.symbol; results = new Map(); selected = null;
    $('results').classList.add('hidden'); $('detail').classList.add('hidden');
    $('stockStatus').textContent = '';
    for (const id of ['overview', 'setup', 'picker']) $(id).classList.remove('hidden');
    drawOverview();
    loadSpan();
  } catch (e) { if (token === loadToken) $('stockStatus').textContent = e.message; }
}
function drawOverview() {
  const s = stock;
  $('name').textContent = s.name;
  $('meta').textContent = [s.symbol, s.sector, s.industry, 'Data up to ' + showDay(s.as_of)].filter(Boolean).join('  ·  ');
  const last200 = s.sma200[s.sma200.length - 1];
  $('stockTiles').innerHTML =
    tile('Last price', '₹' + num(s.price) + ' <small>' + signed(s.change, 2) + '</small>') +
    tile('1-year return', signed(s.return1y)) +
    tile('52-week high', '₹' + num(s.high52)) + tile('52-week low', '₹' + num(s.low52)) +
    tile('RSI (14)', num(s.rsi, 0)) +
    tile('Versus 200 DMA', last200 ? (s.price > last200 ? 'Above' : 'Below') : '-') +
    tile('Avg volume (20 days)', num(s.volume, 0));
  $('warnings').innerHTML = s.repaired.map(([a, b]) => `<div class="notice">Corrected a source data error: prices from ${showDay(a)} to ${showDay(b)} were shown at a multiple of the real level.</div>`).join('') + (s.jumps.length
    ? `<div class="notice">Very large one-day moves on ${s.jumps.slice(-4).map(esc).join(', ')}. This is often a demerger or bonus that the data has not adjusted for, so results around those dates may be wrong.</div>` : '');
  drawPrice();
}
function drawPrice() {
  const from = range === 0 ? 0 : Math.max(0, stock.dates.length - range * 250);
  const cut = a => a.slice(from);
  lineChart($('priceChart'), cut(stock.dates), [
    {name: 'Close', color: 'var(--s1)', values: cut(stock.close)},
    {name: '50 DMA', color: 'var(--s2)', values: cut(stock.sma50)},
    {name: '200 DMA', color: 'var(--s3)', values: cut(stock.sma200)}]);
  $('ranges').innerHTML = [[1, '1Y'], [3, '3Y'], [5, '5Y'], [0, 'Max']].map(([v, t]) => `<button data-r="${v}" class="${v === range ? 'on' : ''}">${t}</button>`).join('');
}
$('ranges').onclick = e => { if (e.target.dataset.r != null) { range = +e.target.dataset.r; drawPrice(); } };
setInterval(async () => {          // refresh the price once a minute while the page is visible
  if (!symbol || document.hidden) return;
  const current = symbol;
  try { const data = await api('/api/stock?symbol=' + encodeURIComponent(current)); if (current === symbol) { stock = data; drawOverview(); } } catch (e) {}
}, 60000);

/* ---------- candle size and dates ---------- */
const PERIODS = [['all', 'All available'], ['60m', '5 years'], ['36m', '3 years'], ['12m', '1 year'], ['6m', '6 months'],
  ['3m', '3 months'], ['1m', '1 month'], ['7d', '1 week'], ['1d', 'Latest day'], ['custom', 'Custom']];

function startOf(last, key) {
  const [y, m, d] = last.split('-').map(Number), amount = parseInt(key, 10);
  if (key.endsWith('d')) return new Date(Date.UTC(y, m - 1, d - amount + 1)).toISOString().slice(0, 10);
  const start = new Date(Date.UTC(y, m - 1 - amount, 1));
  const lastDay = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + 1, 0)).getUTCDate();
  start.setUTCDate(Math.min(d, lastDay));
  return start.toISOString().slice(0, 10);
}
/** Only offer periods that are shorter than the history we actually have. */
function periodChoices() {
  const intraday = frameInfo().intraday;
  if (!span) return [PERIODS[0], PERIODS[PERIODS.length - 1]];
  const first = span.days[0], last = span.days[span.days.length - 1];
  return PERIODS.filter(([key]) => key === 'all' || key === 'custom'
    || ((intraday || !key.endsWith('d')) && startOf(last, key) > first));
}
function drawTimeframes() {
  $('timeframes').innerHTML = timeframes.map(t =>
    `<button type="button" data-tf="${t.key}" class="${t.key === tf ? 'on' : ''}" aria-pressed="${t.key === tf}"><b>${t.label}</b><small>${t.history}</small></button>`).join('');
  const intraday = frameInfo().intraday;
  $('squareBox').classList.toggle('hidden', !intraday);
  const usable = strategies.filter(s => s.tfs.includes(tf)).length;
  const source = span && span.tf === tf
    ? ` Candles from ${span.source}: ${showDay(span.days[0])} to ${showDay(span.days[span.days.length - 1])}.` : '';
  $('tfHint').textContent = (intraday
    ? `${usable} strategies work on ${frameInfo().label} candles, including all day trading rules that fit. Buys are taken at the next candle's open; with day trading on, nothing is bought after 3:00 pm.`
    : `${usable} strategies work on ${frameInfo().label.toLowerCase()} candles. Day trading rules need a 1 minute to 1 hour chart. Averages such as "20-day" count candles.`) + source;
}
function dayMode() { return frameInfo().intraday && $('squareoff').checked; }
function suggestCost() { if (!costTouched) $('cost').value = dayMode() ? '0.1' : '0.3'; }

async function loadSpan() {
  const token = ++spanToken;
  span = null;
  describePeriod();
  try {
    const data = await api('/api/range?' + new URLSearchParams({symbol, tf}));
    if (token !== spanToken) return;
    span = data;
    if (period !== 'custom' && !periodChoices().some(([key]) => key === period)) period = 'all';
    applyPeriod();
    drawTimeframes();
  } catch (e) { if (token === spanToken) $('periodText').textContent = e.message; }
}
function applyPeriod() {
  if (!span) return;
  const first = span.days[0], last = span.days[span.days.length - 1];
  for (const id of ['from', 'to']) { $(id).min = first; $(id).max = last; }
  if (period !== 'custom') {
    const wanted = period === 'all' ? first : startOf(last, period);
    $('from').value = wanted < first ? first : wanted;
    $('to').value = last;
  } else {
    if ($('from').value < first || $('from').value > last) $('from').value = first;
    if ($('to').value > last || $('to').value < first) $('to').value = last;
  }
  describePeriod();
}
const daysInRange = () => span ? span.days.filter(d => d >= $('from').value && d <= $('to').value).length : 0;
function periodProblem() {
  const from = $('from').value, to = $('to').value;
  if (!span) return 'Loading candles. The first time for a stock can take up to a minute...';
  if (!from || !to) return 'Choose both a From and a To date.';
  if (from > to) return 'The From date is after the To date.';
  if (daysInRange() < (frameInfo().intraday ? 1 : 2)) return 'There is too little data between these dates.';
  return '';
}
function describePeriod() {
  $('periods').innerHTML = periodChoices().map(([v, t]) => `<button type="button" data-p="${v}" class="${v === period ? 'on' : ''}" aria-pressed="${v === period}">${t}</button>`).join('');
  const problem = periodProblem();
  if (problem) { $('periodText').textContent = problem; return; }
  const days = daysInRange(), intraday = frameInfo().intraday;
  const unit = tf === '1wk' ? 'weeks' : `trading day${days === 1 ? '' : 's'}`;
  const short = intraday ? days < 20 : days < (tf === '1wk' ? 100 : 130);
  $('periodText').textContent = `${days.toLocaleString('en-IN')} ${unit}.` + (short ? ' A short range gives very few trades, so read the results with care.' : '')
    + (span.note ? ' ' + span.note : '');
}
$('timeframes').onclick = e => {
  const key = e.target.closest('[data-tf]')?.dataset.tf; if (!key || key === tf) return;
  tf = key;
  $('squareoff').checked = tf !== '1h';
  if (period === 'custom') period = 'all';
  drawTimeframes(); suggestCost(); drawLibrary();
  if (symbol) loadSpan();
};
$('squareoff').onchange = suggestCost;
$('cost').oninput = () => costTouched = true;
$('periods').onclick = e => {
  const v = e.target.dataset.p; if (!v) return;
  period = v; applyPeriod();
  if (v === 'custom') $('from').focus();
};
$('from').onchange = $('to').onchange = () => { period = 'custom'; describePeriod(); };

/* ---------- strategy library ---------- */
const available = s => s.tfs.includes(tf);
function shownStrategies() {
  const words = $('find').value.toLowerCase().split(/\s+/).filter(Boolean);
  return strategies.filter(s => {
    if (styleFilter !== 'all' && s.style !== styleFilter) return false;
    if (groupFilter.size && !groupFilter.has(s.group)) return false;
    const text = `${s.id} ${s.name} ${s.group} ${s.buy} ${s.stop} ${s.sell} ${s.note}`.toLowerCase();
    return words.every(w => text.includes(w));
  });
}
const whyOff = s => s.style === 'day' && !frameInfo().intraday ? 'Needs an intraday chart'
  : s.style === 'day' ? 'Needs smaller candles' : s.tfs.includes('1wk') ? 'Daily or weekly chart only' : 'Daily chart only';
function card(s) {
  const on = chosen.has(s.id), off = !available(s);
  const rules = $('conditions').checked
    ? `<dl><dt class="buy">Buy</dt><dd>${esc(s.buy)}</dd><dt class="stop">Stop</dt><dd>${esc(s.stop)}</dd><dt class="sell">Sell</dt><dd>${esc(s.sell)}</dd></dl>` : '';
  return `<label class="pickcard ${off ? 'off' : on ? 'checked' : ''}" style="${hue(s.group)}">
    <div class="title"><input type="checkbox" data-id="${s.id}" ${on && !off ? 'checked' : ''} ${off ? 'disabled' : ''}><span>${esc(s.name)}</span><small class="muted">#${s.id}</small></div>
    <div class="tags"><span class="tag">${esc(s.group)}</span><span class="tag ${s.style}">${s.style === 'day' ? 'Day trade' : 'Swing'}</span>${off ? `<span class="muted small">${whyOff(s)}</span>` : ''}</div>
    ${rules}${s.note && $('conditions').checked ? `<div class="muted small">${esc(s.note)}</div>` : ''}</label>`;
}
function drawLibrary() {
  const shown = shownStrategies().sort((a, b) => available(b) - available(a) || a.group.localeCompare(b.group) || a.id - b.id);
  const scroll = $('library').scrollTop;
  $('library').innerHTML = shown.map(card).join('') || '<div class="muted" style="padding:12px">No strategy matches. Clear the filters.</div>';
  $('library').scrollTop = scroll;
  $('styles').innerHTML = [['all', 'All'], ['day', 'Day trade'], ['swing', 'Swing']].map(([v, t]) =>
    `<button type="button" data-style="${v}" class="${v === styleFilter ? 'on' : ''}">${t} (${strategies.filter(s => v === 'all' || s.style === v).length})</button>`).join('');
  const groups = [...new Set(strategies.map(s => s.group))];
  $('categories').innerHTML = groups.map(g =>
    `<button type="button" class="chip ${groupFilter.has(g) ? 'on' : ''}" style="${hue(g)}" data-group="${esc(g)}" aria-pressed="${groupFilter.has(g)}">${esc(g)} (${strategies.filter(s => s.group === g).length})</button>`).join('')
    + (groupFilter.size ? '<button type="button" class="chip" style="--hue:0" data-group="">Clear categories</button>' : '');
  $('shownText').textContent = `${shown.length} shown`;
  const off = strategies.filter(s => !available(s)).length;
  $('offNote').classList.toggle('hidden', !off);
  $('offNote').textContent = `${off} of ${strategies.length} strategies cannot be ticked on ${frameInfo().label} candles. `
    + 'They are greyed out at the bottom of the list, and each one says what it needs. To use them, change the candle size in step 2.';
  syncRunButton();
}
const runIds = () => strategies.filter(s => chosen.has(s.id) && available(s)).map(s => s.id);
function syncRunButton() {
  const n = runIds().length, usable = strategies.filter(available).length;
  $('run').textContent = `▶ Run ${n} strateg${n === 1 ? 'y' : 'ies'} on ${frameInfo().label} candles`;
  $('run').disabled = !n;
  $('pickCount').textContent = `${n} of ${usable} usable strategies selected`;
  $('runText').textContent = n ? '' : 'Select at least one strategy that works on this candle size.';
}
$('library').onchange = e => {
  const id = +e.target.dataset.id; if (!id) return;
  e.target.checked ? chosen.add(id) : chosen.delete(id);
  e.target.closest('.pickcard').classList.toggle('checked', e.target.checked);
  syncRunButton();
};
$('find').oninput = drawLibrary;
$('conditions').onchange = drawLibrary;
$('styles').onclick = e => { const v = e.target.dataset.style; if (v) { styleFilter = v; drawLibrary(); } };
$('categories').onclick = e => {
  const g = e.target.dataset.group; if (g == null) return;
  if (!g) groupFilter.clear(); else if (!groupFilter.delete(g)) groupFilter.add(g);
  drawLibrary();
};
$('selShown').onclick = () => { shownStrategies().forEach(s => chosen.add(s.id)); drawLibrary(); };
$('unselShown').onclick = () => { shownStrategies().forEach(s => chosen.delete(s.id)); drawLibrary(); };
$('onlyShown').onclick = () => { chosen = new Set(shownStrategies().map(s => s.id)); drawLibrary(); };
$('openTest').onclick = () => $('setup').scrollIntoView({behavior: 'smooth'});

/* ---------- running ---------- */
$('run').onclick = () => {
  if (!symbol) return;
  describePeriod();
  if (periodProblem()) { $('periodText').scrollIntoView({behavior: 'smooth', block: 'center'}); return; }
  const ids = runIds();
  runOptions = {symbol, tf, squareoff: $('squareoff').checked ? '1' : '0', from: $('from').value, to: $('to').value,
    cost: $('cost').value || '0.3'};
  results = new Map(); selected = null; sortKey = 'id'; sortDir = 1;
  detailToken++;
  $('detail').classList.add('hidden');
  $('resultWarning').innerHTML = '';
  $('results').classList.remove('hidden');
  $('progressBox').classList.remove('hidden');
  $('bar').value = 0; $('bar').max = ids.length;
  $('progressText').textContent = 'Downloading data...';
  const head = `${symbol} · ${frameInfo().label}${dayMode() ? ' · day trading' : ''}`;
  $('resultTitle').textContent = `${head} · ${showDay(runOptions.from)} to ${showDay(runOptions.to)}`;
  $('luck').textContent = `You are testing ${ids.length} strategies on one stock, so some will look good by luck alone. Trust a result more if it has many trades, stayed positive in the later period, and also works on other stocks.`
    + (frameInfo().intraday && span.days.length < 250 ? ` This data covers only ${span.days.length} trading days.` : '');
  $('rGroup').innerHTML = '<option value="">All categories</option>' + [...new Set(strategies.filter(s => ids.includes(s.id)).map(s => s.group))].map(g => `<option>${esc(g)}</option>`).join('');
  $('rVerdict').innerHTML = '<option value="">All verdicts</option>' + Object.keys(VERDICTS).map(v => `<option>${v}</option>`).join('');
  $('rFind').value = '';
  render();
  $('results').scrollIntoView({behavior: 'smooth'});
  if (source) source.close();
  $('run').disabled = true;
  source = new EventSource('/api/run?' + new URLSearchParams({...runOptions, ids: ids.join(',')}));
  const stop = text => { source.close(); syncRunButton(); $('progressText').textContent = text; };
  source.addEventListener('period', e => {
    const p = JSON.parse(e.data);
    $('resultTitle').textContent = `${head} · ${showDay(p.from)} to ${showDay(p.to)} (${p.bars.toLocaleString('en-IN')} candles)`;
    $('resultWarning').innerHTML = (p.note ? `<div class="notice">${esc(p.note)}</div>` : '')
      + (p.jumps.length ? `<div class="notice">This range has ${p.jumps.length} very large price jump(s), for example ${p.jumps.slice(-4).map(esc).join(', ')}. The data may not be adjusted there, so some trades may be wrong.</div>` : '');
  });
  source.addEventListener('progress', e => { const p = JSON.parse(e.data); $('bar').value = p.done; $('progressText').textContent = `Testing ${p.done + 1} of ${p.total}: ${p.name}`; });
  source.addEventListener('result', e => { const r = JSON.parse(e.data); results.set(r.id, r); queueRender(); });
  source.addEventListener('done', e => {
    const d = JSON.parse(e.data); $('bar').value = d.total;
    const skipped = [...results.values()].filter(r => r.status !== 'ok').length;
    render();
    stop(`Finished: ${d.total - skipped} strategies tested` + (skipped ? `, ${skipped} skipped (see the reason in the table).` : '.'));
  });
  source.addEventListener('failed', e => stop(JSON.parse(e.data).error));
  source.onerror = () => stop('The connection to the program was lost. Is it still running?');
};

/* ---------- results table ---------- */
const VERDICTS = {'Held up': ['var(--good)', '✓', 'good'], 'Slightly positive': ['var(--warn)', '~', 'warn'], 'Lost money': ['var(--bad)', '✕', 'bad'],
  'Too few trades': ['#6f7488', '?', ''], 'No trades': ['#6f7488', '–', '']};
const badge = v => { const [color, icon, tone] = VERDICTS[v] || VERDICTS['No trades']; return `<span class="badge ${tone}"><span class="dot" style="background:${color}">${icon}</span>${v}</span>`; };
const columns = () => [
  ['id', '#'], ['name', 'Strategy', 'text'], ['verdict', 'Verdict', 'text'], ['signals', 'Signals'],
  runOptions && timeframes.find(t => t.key === runOptions.tf)?.intraday ? ['signals_per_day', 'Per day'] : ['signals_per_month', 'Per month'],
  ['trades', 'Trades'], ['win_rate', 'Win % / Loss %'], ['avg_win', 'Avg win'], ['avg_loss', 'Avg loss'], ['avg_ret', 'Avg per trade'],
  ['profit_factor', 'Profit factor'], ['total_return', 'Total return'], ['max_drawdown', 'Max fall']];

function visibleRows() {
  const text = $('rFind').value.trim().toLowerCase(), group = $('rGroup').value, verdict = $('rVerdict').value;
  return [...results.values()].filter(r =>
    (!$('enough').checked || (r.status === 'ok' && r.trades >= 20))
    && (!group || r.group === group) && (!verdict || r.verdict === verdict)
    && (!text || r.name.toLowerCase().includes(text))
  ).sort((a, b) => {
    const x = a[sortKey], y = b[sortKey];
    if (x == null && y == null) return a.id - b.id;
    if (x == null) return 1;
    if (y == null) return -1;
    return (typeof x === 'string' ? x.localeCompare(y) : x - y) * sortDir;
  });
}
let renderQueued = false;
function queueRender() {          // results arrive fast: redraw at most a few times a second
  if (renderQueued) return;
  renderQueued = true;
  setTimeout(() => { renderQueued = false; render(); }, 150);
}
function render() {
  const cols = columns(), perKey = cols[4][0];
  $('thead').innerHTML = '<tr>' + cols.map(([k, t, c]) => `<th class="${c || ''}" data-k="${k}">${t}${k === sortKey ? (sortDir > 0 ? ' ▲' : ' ▼') : ''}</th>`).join('') + '</tr>';
  const rows = visibleRows();
  $('tbody').innerHTML = rows.map(r => {
    const tag = `<span class="tag" style="${hue(r.group)}">${esc(r.group)}</span>`;
    if (r.status !== 'ok') return `<tr><td>${r.id}</td><td class="text">${esc(r.name)} ${tag}</td><td class="text muted" colspan="11">Not tested. ${esc(r.reason)}</td></tr>`;
    const split = r.win_rate == null ? '-' : `${num(r.win_rate, 0)} / ${num(r.loss_rate, 0)}<span class="split"><i style="width:${r.win_rate}%;background:var(--s1)"></i><i style="width:${r.loss_rate}%;background:var(--neg)"></i></span>`;
    const pf = r.profit_factor == null ? (r.wins ? 'no losses' : '-') : num(r.profit_factor);
    const now = r.signal_now ? ' <b class="up">● Buy signal on last candle</b>' : '';
    const note = r.note ? `<span class="muted small"> ${esc(r.note)}</span>` : '';
    return `<tr class="pick ${r.id === selected ? 'sel' : ''}" data-id="${r.id}" tabindex="0"><td>${r.id}</td><td class="text"><b>${esc(r.name)}</b>${now}<div>${tag}${note}</div></td><td class="text">${badge(r.verdict)}</td>
      <td>${r.signals}</td><td>${num(r[perKey], perKey === 'signals_per_day' ? 2 : 1)}</td><td>${r.trades}</td><td>${split}</td>
      <td>${signed(r.avg_win)}</td><td>${signed(r.avg_loss)}</td><td>${signed(r.avg_ret, 2)}</td><td>${pf}</td>
      <td>${signed(r.total_return)}</td><td>${pct(r.max_drawdown)}</td></tr>`;
  }).join('');
  $('rowText').textContent = results.size ? `${rows.length} of ${results.size} shown` : '';
  drawSummary();
}
function drawSummary() {
  const ok = [...results.values()].filter(r => r.status === 'ok');
  $('leadersBox').classList.toggle('hidden', !ok.length);
  if (!ok.length) { $('summary').innerHTML = ''; return; }
  const solid = ok.filter(r => r.trades >= 20);
  const best = key => solid.reduce((a, r) => (!a || r[key] > a[key]) ? r : a, null);
  const label = (r, key, fmt) => r ? `${fmt(r[key])} <div class="muted small">${esc(r.name)}, ${r.trades} trades</div>` : '- <div class="muted small">none has 20+ trades</div>';
  $('summary').innerHTML =
    tile('Tested', ok.length) +
    tile('Held up (20+ trades)', ok.filter(r => r.verdict === 'Held up').length) +
    tile('Made money per trade', `${solid.filter(r => r.avg_ret > 0).length} <small class="muted">of ${solid.length}</small>`) +
    tile('Highest win rate', label(best('win_rate'), 'win_rate', v => num(v, 0) + '%')) +
    tile('Buy and hold, same period', signed(ok[0].buy_hold)) +
    tile('Buy signals on last candle', ok.filter(r => r.signal_now).length);
  const top = solid.slice().sort((a, b) => b.avg_ret - a.avg_ret).slice(0, 5);
  $('leaders').innerHTML = top.map((r, i) => `<button type="button" class="leader" data-id="${r.id}"><span class="medal">${i + 1}</span><span class="tag" style="${hue(r.group)}">${esc(r.group)}</span>
    <strong>${esc(r.name)}</strong><em>${signed(r.avg_ret, 2)}</em> <span class="muted small">per trade · ${r.trades} trades · ${num(r.win_rate, 0)}% won</span></button>`).join('')
    || '<div class="muted">No strategy has 20 or more trades in this period. Choose a longer period or a smaller candle size.</div>';
}
$('thead').onclick = e => {
  const k = e.target.closest('th')?.dataset.k; if (!k) return;
  sortDir = k === sortKey ? -sortDir : (k === 'id' || k === 'name' ? 1 : -1);
  sortKey = k; render();
};
for (const id of ['enough', 'rGroup', 'rVerdict']) $(id).onchange = render;
$('rFind').oninput = render;
$('tbody').onclick = e => { const tr = e.target.closest('tr.pick'); if (tr) openDetail(+tr.dataset.id); };
$('tbody').onkeydown = e => { if (e.key === 'Enter') $('tbody').onclick(e); };
$('leaders').onclick = e => { const b = e.target.closest('[data-id]'); if (b) openDetail(+b.dataset.id); };
$('csv').onclick = () => {
  if (!runOptions) return;
  const keys = ['id', 'name', 'group', 'style', 'status', 'signals', 'signals_per_day', 'signals_per_month', 'trades', 'trades_per_month', 'wins', 'losses', 'win_rate', 'loss_rate', 'avg_win', 'avg_loss', 'avg_ret', 'avg_r', 'profit_factor', 'total_return', 'sized_return', 'max_drawdown', 'avg_hold', 'verdict', 'reason'];
  const cell = v => v == null ? '' : '"' + String(typeof v === 'number' ? +v.toFixed(3) : v).replace(/"/g, '""') + '"';
  const extra = [runOptions.symbol, runOptions.tf, runOptions.from, runOptions.to];
  const text = [['symbol', 'timeframe', 'from', 'to', ...keys].join(','),
    ...[...results.values()].sort((a, b) => a.id - b.id).map(r => [...extra, ...keys.map(k => r[k])].map(cell).join(','))].join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {type: 'text/csv'}));
  a.download = `backtest_${runOptions.symbol}_${runOptions.tf}_${runOptions.from}_to_${runOptions.to}.csv`;
  a.click(); URL.revokeObjectURL(a.href);
};

/* ---------- one strategy ---------- */
async function openDetail(id) {
  selected = id; render();
  const token = ++detailToken, box = $('detail');
  box.classList.remove('hidden');
  box.innerHTML = '<span class="muted">Loading...</span>';
  box.scrollIntoView({behavior: 'smooth'});
  let d;
  try { d = await api('/api/detail?' + new URLSearchParams({...runOptions, id})); }
  catch (e) { box.textContent = e.message; return; }
  if (token !== detailToken) return;
  if (d.status !== 'ok') { box.textContent = d.reason; return; }
  const part = (label, p) => tile(label, p.trades ? `${signed(p.avg_ret, 2)} <div class="muted small">${p.trades} trades, ${num(p.win_rate, 0)}% won</div>` : '- <div class="muted small">no trades</div>');
  const per = d.intraday ? 'day' : 'month';
  const s = d.series;
  box.innerHTML = `<div class="head"><h2 class="grow">${d.id}. ${esc(d.name)}</h2><span class="tag" style="${hue(d.group)}">${esc(d.group)}</span>${badge(d.verdict)}</div>
    ${d.note ? `<div class="muted small">${esc(d.note)}</div>` : ''}
    <div class="rulebox"><div class="b"><b>Buy when</b>${esc(d.buy)}</div><div class="s"><b>Stop loss</b>${esc(d.stop)}</div><div class="t"><b>Sell / target</b>${esc(d.sell)}</div></div>
    <div class="tiles">${tile('Won / lost', d.wins + ' / ' + d.losses)}${tile('Average result in R', num(d.avg_r))}${tile('Average candles held', num(d.avg_hold, 1))}
      ${tile('Return risking 1% per trade', signed(d.sized_return))}${part('Earlier 70% of period', d.earlier)}${part('Later 30% of period', d.later)}</div>
    <h3>Where it bought and sold${d.intraday ? ' (300 candles up to the latest trade)' : ''}</h3>
    <div class="legend"><span><i class="key" style="background:var(--s1)"></i>Close</span><span><span style="color:var(--s3)">▲</span> Buy</span><span><span style="color:var(--s2)">▼</span> Sell</span></div><div class="chart" id="dPrice"></div>
    <h3>Return over time: strategy against buy and hold</h3>
    <div class="legend"><span><i class="key" style="background:var(--s1)"></i>Strategy</span><span><i class="key" style="background:var(--s2)"></i>Buy and hold</span></div><div class="chart" id="dEquity"></div>
    <h3>How many times the buy condition came each ${per} (latest ${d.activity.length} ${per}s)</h3><div class="chart" id="dActivity"></div>
    <h3>Trades (${d.trade_total.toLocaleString('en-IN')}${d.trade_total > d.trade_list.length ? `, latest ${d.trade_list.length} shown` : ''})</h3>
    <div class="scroll" style="max-height:360px"><table><thead><tr><th class="text">Bought</th><th>Price</th><th>Stop</th><th class="text">Sold</th><th>Price</th><th class="text">Why</th><th>Result</th><th>R</th></tr></thead><tbody>${
      d.trade_list.slice().reverse().map(t => `<tr><td class="text">${t.entry_date}</td><td>${num(t.entry)}</td><td>${num(t.stop)}</td><td class="text">${t.open ? '-' : t.exit_date}</td><td>${num(t.exit)}</td><td class="text">${esc(t.reason)}${t.half_booked ? ' (half booked at 2R)' : ''}</td><td>${signed(t.ret, 2)}</td><td>${num(t.r)}</td></tr>`).join('') || '<tr><td class="text muted" colspan="8">No trades in this period.</td></tr>'
    }</tbody></table></div>`;
  lineChart($('dPrice'), d.price.dates, [{name: 'Close', color: 'var(--s1)', values: d.price.close}], {
    fmt: v => num(v, 0),
    markers: d.trade_list.flatMap(t => [{date: t.entry_date, price: t.entry, type: 'buy'}, ...(t.open ? [] : [{date: t.exit_date, price: t.exit, type: 'sell'}])])});
  lineChart($('dEquity'), s.dates, [{name: 'Strategy', color: 'var(--s1)', values: s.strategy}, {name: 'Buy and hold', color: 'var(--s2)', values: s.hold}], {height: 220, fmt: v => num(v, 0) + '%'});
  barChart($('dActivity'), d.activity);
}

/* ---------- start ---------- */
$('quick').innerHTML = ['RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'SBIN', 'TATASTEEL'].map(s => `<button data-s="${s}.NS">${s}</button>`).join('');
$('quick').onclick = e => { if (e.target.dataset.s) loadStock(e.target.dataset.s); };
let resizing;
window.onresize = () => { clearTimeout(resizing); resizing = setTimeout(() => { if (stock) drawPrice(); }, 200); };
Promise.all([api('/api/strategies'), api('/api/timeframes')]).then(([list, frames]) => {
  strategies = list; timeframes = frames; chosen = new Set(list.map(s => s.id));
  const days = list.filter(s => s.style === 'day').length;
  $('heroPills').innerHTML = [`${list.length} strategies`, `${days} day trading`, `${list.length - days} swing`, `${frames.length} candle sizes`]
    .map(t => `<span>${t}</span>`).join('');
  drawTimeframes(); drawLibrary(); describePeriod();
}).catch(e => $('stockStatus').textContent = e.message);
