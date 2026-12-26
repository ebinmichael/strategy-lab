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

const HUES = {'Breakouts': 232, 'Moving averages': 210, 'Trend following': 262, 'Momentum': 12, 'Pullbacks': 190, 'Mean reversion': 292,
  'Volume': 158, 'Candlestick patterns': 42, 'Price action': 28, 'Chart patterns': 118, 'Smart money': 332, 'Calendar & events': 88,
  'Opening range': 20, 'VWAP': 200, 'Pivots & levels': 248, 'Gaps & intraday momentum': 350, 'Time of day': 272};
const hue = group => `--hue:${HUES[group] ?? 220}`;

let strategies = [], timeframes = [], chosen = new Set(), stock = null, symbol = null,
    tf = '1d', span = null, period = 'all', results = new Map(), source = null, runId = '', runOptions = null,
    sortKey = 'id', sortDir = 1, range = 1, selected = null, costTouched = false,
    styleFilter = 'all', loadToken = 0, spanToken = 0, detailToken = 0;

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
    const trades = markers.filter(m => m.date === dates[i]).map(m => `<div><b>${m.label || (m.type === 'buy' ? 'Buy' : 'Sell')}</b> at ${num(m.price)}</div>`).join('');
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
    haltRun();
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
    ? `${usable} strategies work on ${frameInfo().label} candles, including all day trading rules that fit. Trades are taken at the next candle's open; with day trading on, no new trade after 3:00 pm.`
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
    syncRunButton();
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
const GROUPS = [['Breakouts', '🚀'], ['Moving averages', '📈'], ['Trend following', '🧭'], ['Momentum', '⚡'], ['Pullbacks', '↩️'],
  ['Mean reversion', '🔁'], ['Volume', '📊'], ['Candlestick patterns', '🕯️'], ['Price action', '🧱'], ['Chart patterns', '📐'],
  ['Smart money', '🐋'], ['Calendar & events', '📅'], ['Opening range', '🔔'], ['VWAP', '⚖️'], ['Pivots & levels', '🎯'],
  ['Gaps & intraday momentum', '🌅'], ['Time of day', '⏰']];
const ICON = new Map(GROUPS);
const PRESETS = [['classic', '⭐ Classic', s => s.id <= 146], ['buy', '▲ All buy', s => s.side === 'buy'],
  ['day', '⏱ All day trading', s => s.style === 'day'], ['swing', '🗓 All swing', s => s.style === 'swing'],
  ['all', '💯 Everything', () => true], ['none', '✕ Clear', () => false]];
const count = n => n.toLocaleString('en-IN');
const available = s => s.tfs.includes(tf);
const whyOff = s => s.style === 'day' && !frameInfo().intraday ? 'Needs an intraday chart'
  : s.style === 'day' ? 'Needs smaller candles' : s.tfs.includes('1wk') ? 'Daily or weekly chart only' : 'Daily chart only';

let families = [], openGroup = null, sideFilter = 'all', familyLimit = 60;

/** One card per idea: all its settings, buy and short side together. */
function buildFamilies() {
  const byId = new Map(strategies.map(s => [s.id, s])), map = new Map();
  for (const s of strategies) {
    const root = byId.get(s.base) || s, key = root.group + '|' + root.family;
    if (!map.has(key)) map.set(key, {index: map.size, group: root.group, members: []});
    s.fam = map.get(key);
    s.fam.members.push(s);
    s.text = `${s.id} ${s.name} ${s.group} ${s.family} ${s.buy} ${s.stop} ${s.sell} ${s.note}`.toLowerCase();
  }
  families = [...map.values()];
}
const words = () => $('find').value.toLowerCase().split(/\s+/).filter(Boolean);
const inFilters = s => (styleFilter === 'all' || s.style === styleFilter) && (sideFilter === 'all' || s.side === sideFilter);
function shownStrategies() {
  const w = words();
  return strategies.filter(s => (!openGroup || s.group === openGroup) && inFilters(s) && w.every(x => s.text.includes(x)));
}
const pickedOf = list => list.filter(s => chosen.has(s.id)).length;
const setPicked = (list, on) => list.forEach(s => on ? chosen.add(s.id) : chosen.delete(s.id));

function drawCategories(browsing) {
  const box = $('categories');
  box.classList.toggle('compact', browsing);
  box.innerHTML = GROUPS.map(([g, icon]) => {
    const all = strategies.filter(s => s.group === g && inFilters(s));
    if (!all.length) return '';
    const usable = all.filter(available), picked = pickedOf(usable);
    if (browsing) return `<button type="button" class="chip ${g === openGroup ? 'on' : ''}" style="${hue(g)}" data-open="${esc(g)}">${icon} ${esc(g)} <small>${picked}/${usable.length}</small></button>`;
    return `<div class="cat ${picked ? 'some' : ''} ${usable.length ? '' : 'off'}" style="${hue(g)}" data-open="${esc(g)}" tabindex="0" role="button">
      <span class="icon">${icon}</span><b>${esc(g)}</b><small>${count(all.length)} strategies</small>
      <span class="meter"><i style="width:${usable.length ? 100 * picked / usable.length : 0}%"></i></span>
      <span class="catfoot"><span>${usable.length ? `${count(picked)} selected` : 'Needs another candle size'}</span>
      <button type="button" data-all="${esc(g)}" ${usable.length ? '' : 'disabled'}>${usable.length && picked === usable.length ? 'Unselect' : 'Select all'}</button></span></div>`;
  }).join('');
}

function familyCard(family, members) {
  const usable = members.filter(available), picked = pickedOf(usable), first = members[0];
  const full = usable.length && picked === usable.length;
  const chip = s => {
    const short = s.side === 'short', on = chosen.has(s.id) && available(s);
    const tip = `#${s.id} ${s.name}\n${short ? 'Short' : 'Buy'}: ${s.buy}\nStop: ${s.stop}\n${short ? 'Cover' : 'Sell'}: ${s.sell}${available(s) ? '' : '\n' + whyOff(s)}`;
    return `<button type="button" class="v ${s.side} ${on ? 'on' : ''}" data-id="${s.id}" ${available(s) ? '' : 'disabled'} aria-pressed="${on}" title="${esc(tip)}">${esc(s.variant || (short ? '▼ Short' : '▲ Buy'))}</button>`;
  };
  const rows = first.variant
    ? ['buy', 'short'].map(side => {
        const list = members.filter(s => s.side === side);
        return list.length ? `<div class="variants"><span class="side ${side}">${side === 'buy' ? '▲ Buy' : '▼ Short'}</span>${list.map(chip).join('')}</div>` : '';
      }).join('')
    : `<div class="variants">${members.map(chip).join('')}</div>`;
  const short = first.side === 'short';
  const rules = $('conditions').checked
    ? `<dl><dt class="buy">${short ? 'Short' : 'Buy'}</dt><dd>${esc(first.buy)}</dd><dt class="stop">Stop</dt><dd>${esc(first.stop)}</dd><dt class="sell">${short ? 'Cover' : 'Sell'}</dt><dd>${esc(first.sell)}</dd></dl>`
      + (first.note ? `<div class="muted small">${esc(first.note)}</div>` : '') : '';
  return `<div class="fam ${usable.length ? '' : 'off'} ${picked ? 'checked' : ''}" style="${hue(family.group)}">
    <label class="title"><input type="checkbox" data-fam="${family.index}" ${full ? 'checked' : ''} ${picked && !full ? 'data-part' : ''} ${usable.length ? '' : 'disabled'}><span>${esc(first.family)}</span><small class="muted">${picked}/${members.length}</small></label>
    <div class="tags"><span class="tag">${esc(family.group)}</span><span class="tag ${first.style}">${first.style === 'day' ? 'Day trade' : 'Swing'}</span>${usable.length ? '' : `<span class="muted small">${whyOff(first)}</span>`}</div>
    ${rules}${rows}</div>`;
}

function drawLibrary() {
  const browsing = !!(openGroup || words().length);
  drawCategories(browsing);
  $('browser').classList.toggle('hidden', !browsing);
  if (browsing) {
    const shown = shownStrategies(), byFamily = new Map();
    for (const s of shown) { if (!byFamily.has(s.fam)) byFamily.set(s.fam, []); byFamily.get(s.fam).push(s); }
    const list = [...byFamily].sort((a, b) => b[1].some(available) - a[1].some(available) || a[0].index - b[0].index);
    const scroll = $('library').scrollTop;
    $('library').innerHTML = list.slice(0, familyLimit).map(([f, members]) => familyCard(f, members)).join('')
      || '<div class="muted" style="padding:12px">No strategy matches. Clear the search or the filters.</div>';
    $('library').scrollTop = scroll;
    $('library').querySelectorAll('input[data-part]').forEach(el => el.indeterminate = true);
    $('more').classList.toggle('hidden', list.length <= familyLimit);
    $('more').textContent = `Show more (${list.length - familyLimit} more ideas)`;
    $('browseTitle').textContent = `${openGroup ? ICON.get(openGroup) + ' ' + openGroup : 'Search results'} · ${count(shown.length)} strategies from ${count(list.length)} ideas`;
  }
  $('presets').innerHTML = PRESETS.map(([key, label, test]) => {
    const n = strategies.filter(test).length;
    const on = key !== 'none' && chosen.size === n && strategies.every(s => chosen.has(s.id) === test(s));
    return `<button type="button" data-preset="${key}" class="${on ? 'on' : ''}">${label}${key === 'none' ? '' : ` <small>${count(n)}</small>`}</button>`;
  }).join('');
  const seg = (options, current, attr) => options.map(([v, t]) => `<button type="button" data-${attr}="${v}" class="${v === current ? 'on' : ''}" aria-pressed="${v === current}">${t}</button>`).join('');
  $('sides').innerHTML = seg([['all', 'Buy & short'], ['buy', '▲ Buy'], ['short', '▼ Short']], sideFilter, 'side');
  $('styles').innerHTML = seg([['all', 'All'], ['day', 'Day trade'], ['swing', 'Swing']], styleFilter, 'style');
  const off = strategies.filter(s => !available(s)).length;
  $('offNote').classList.toggle('hidden', !off);
  $('offNote').textContent = `${count(off)} of ${count(strategies.length)} strategies cannot run on ${frameInfo().label} candles (they are greyed out). To use them, change the candle size in step 2.`;
  syncRunButton();
}

const runIds = () => strategies.filter(s => chosen.has(s.id) && available(s)).map(s => s.id);
/** A rough time for a run: longer histories take longer. */
function waitText(n) {
  const seconds = n * (0.006 + (span?.bars || 2500) * 1.6e-6);
  return seconds < 8 ? '' : seconds < 90 ? `Takes about ${Math.round(seconds / 5) * 5} seconds.` : `Takes about ${Math.round(seconds / 60)} minutes.`;
}
function syncRunButton() {
  const n = runIds().length, waiting = chosen.size - n;
  $('run').textContent = `▶ Run ${count(n)} strateg${n === 1 ? 'y' : 'ies'} on ${frameInfo().label} candles`;
  $('run').disabled = !n;
  $('pickCount').textContent = `${count(chosen.size)} of ${count(strategies.length)} selected`;
  $('runText').textContent = !n ? 'Select at least one strategy that works on this candle size.'
    : [waiting ? `${count(waiting)} of your selection need another candle size.` : '', waitText(n)].filter(Boolean).join(' ');
}

$('presets').onclick = e => {
  const key = e.target.closest('[data-preset]')?.dataset.preset; if (!key) return;
  const test = PRESETS.find(p => p[0] === key)[2];
  chosen = new Set(strategies.filter(test).map(s => s.id));
  drawLibrary();
};
$('categories').onclick = e => {
  const all = e.target.closest('[data-all]')?.dataset.all;
  if (all) {
    const usable = strategies.filter(s => s.group === all && inFilters(s) && available(s));
    setPicked(usable, pickedOf(usable) < usable.length);
    return drawLibrary();
  }
  const g = e.target.closest('[data-open]')?.dataset.open; if (!g) return;
  openGroup = g === openGroup ? null : g;
  familyLimit = 60; $('library').scrollTop = 0;
  drawLibrary();
};
$('categories').onkeydown = e => { if (e.key === 'Enter' && e.target.classList.contains('cat')) $('categories').onclick(e); };
$('library').onclick = e => {
  const id = +e.target.closest('button[data-id]')?.dataset.id; if (!id) return;
  chosen.has(id) ? chosen.delete(id) : chosen.add(id);
  drawLibrary();
};
$('library').onchange = e => {
  const index = e.target.dataset.fam; if (index == null) return;
  const shown = new Set(shownStrategies());
  setPicked(families[index].members.filter(s => shown.has(s) && available(s)), e.target.checked);
  drawLibrary();
};
let finding;
$('find').oninput = () => { clearTimeout(finding); finding = setTimeout(() => { familyLimit = 60; $('library').scrollTop = 0; drawLibrary(); }, 150); };
$('conditions').onchange = drawLibrary;
$('sides').onclick = e => { const v = e.target.dataset.side; if (v) { sideFilter = v; drawLibrary(); } };
$('styles').onclick = e => { const v = e.target.dataset.style; if (v) { styleFilter = v; drawLibrary(); } };
$('back').onclick = () => { openGroup = null; $('find').value = ''; drawLibrary(); };
$('more').onclick = () => { familyLimit += 60; drawLibrary(); };
$('selShown').onclick = () => { setPicked(shownStrategies(), true); drawLibrary(); };
$('unselShown').onclick = () => { setPicked(shownStrategies(), false); drawLibrary(); };
$('onlyShown').onclick = () => { chosen = new Set(shownStrategies().map(s => s.id)); drawLibrary(); };
$('openTest').onclick = () => $('setup').scrollIntoView({behavior: 'smooth'});

/* ---------- running ---------- */
/** [1,2,3,9] -> "1-3,9" */
function ranges(ids) {
  const out = [];
  for (let i = 0, j = 0; i < ids.length; i = j + 1) {
    for (j = i; ids[j + 1] === ids[j] + 1; j++);
    out.push(i === j ? ids[i] : `${ids[i]}-${ids[j]}`);
  }
  return out.join(',');
}
/** Stop the run in progress, in this page and on the server. */
function haltRun() {
  if (!source) return;
  source.close();
  source = null;
  fetch('/api/stop?run=' + runId).catch(() => {});
}
function endRun(text) {
  haltRun();
  $('stop').classList.add('hidden');
  syncRunButton();
  if (sortKey === 'id') { sortKey = 'rank'; sortDir = -1; }      // finished: best first
  render();
  $('progressText').textContent = text;
}
$('stop').onclick = () => endRun(`Stopped after ${count(results.size)} strategies.`);
$('run').onclick = () => {
  if (!symbol) return;
  describePeriod();
  if (periodProblem()) { $('periodText').scrollIntoView({behavior: 'smooth', block: 'center'}); return; }
  const ids = runIds();
  runOptions = {symbol, tf, squareoff: $('squareoff').checked ? '1' : '0', from: $('from').value, to: $('to').value,
    cost: $('cost').value || '0.3'};
  results = new Map(); selected = null; sortKey = 'id'; sortDir = 1; rowLimit = 100;
  detailToken++;
  $('detail').classList.add('hidden');
  $('resultWarning').innerHTML = '';
  $('results').classList.remove('hidden');
  $('progressBox').classList.remove('hidden');
  $('stop').classList.remove('hidden');
  $('bar').value = 0; $('bar').max = ids.length;
  $('progressText').textContent = 'Downloading data...';
  const head = `${symbol} · ${frameInfo().label}${dayMode() ? ' · day trading' : ''}`;
  $('resultTitle').textContent = `${head} · ${showDay(runOptions.from)} to ${showDay(runOptions.to)}`;
  $('luck').textContent = `You are testing ${count(ids.length)} strategies on one stock, so many will look good by luck alone. Trust a result more if it has many trades, stayed positive in the later period, and also works on other stocks.`
    + (frameInfo().intraday && span.days.length < 250 ? ` This data covers only ${span.days.length} trading days.` : '');
  $('rGroup').innerHTML = '<option value="">All categories</option>' + [...new Set(strategies.filter(s => chosen.has(s.id) && available(s)).map(s => s.group))].map(g => `<option>${esc(g)}</option>`).join('');
  $('rVerdict').innerHTML = '<option value="">All verdicts</option>' + Object.keys(VERDICTS).map(v => `<option>${v}</option>`).join('');
  $('rFind').value = ''; $('rSide').value = '';
  render();
  $('results').scrollIntoView({behavior: 'smooth'});
  haltRun();
  $('run').disabled = true;
  runId = Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  source = new EventSource('/api/run?' + new URLSearchParams({...runOptions, run: runId, ids: ranges(ids)}));
  source.addEventListener('period', e => {
    const p = JSON.parse(e.data);
    $('resultTitle').textContent = `${head} · ${showDay(p.from)} to ${showDay(p.to)} (${p.bars.toLocaleString('en-IN')} candles)`;
    $('resultWarning').innerHTML = (p.note ? `<div class="notice">${esc(p.note)}</div>` : '')
      + (p.jumps.length ? `<div class="notice">This range has ${p.jumps.length} very large price jump(s), for example ${p.jumps.slice(-4).map(esc).join(', ')}. The data may not be adjusted there, so some trades may be wrong.</div>` : '');
  });
  source.addEventListener('waiting', () => { $('progressText').textContent = 'Another backtest is running on the server. Yours starts when it ends.'; });
  source.addEventListener('progress', e => { const p = JSON.parse(e.data); $('bar').value = p.done; $('progressText').textContent = `Testing ${count(p.done + 1)} of ${count(p.total)}: ${p.name}`; });
  source.addEventListener('result', e => { const r = JSON.parse(e.data); results.set(r.id, r); queueRender(); });
  source.addEventListener('done', e => {
    const d = JSON.parse(e.data); $('bar').value = d.total;
    const skipped = [...results.values()].filter(r => r.status !== 'ok').length;
    endRun(`Finished: ${count(d.total - skipped)} strategies tested` + (skipped ? `, ${count(skipped)} skipped (see the reason in the table).` : '.'));
  });
  source.addEventListener('failed', e => endRun(JSON.parse(e.data).error));
  source.onerror = () => endRun('The connection to the program was lost. Is it still running?');
};

/* ---------- results table ---------- */
const VERDICTS = {'Held up': ['var(--good)', '✓', 'good'], 'Slightly positive': ['var(--warn)', '~', 'warn'], 'Lost money': ['var(--bad)', '✕', 'bad'],
  'Too few trades': ['#6f7488', '?', ''], 'No trades': ['#6f7488', '–', '']};
const RANK = {'Held up': 4, 'Slightly positive': 3, 'Lost money': 2, 'Too few trades': 1, 'No trades': 0};
const badge = v => { const [color, icon, tone] = VERDICTS[v] || VERDICTS['No trades']; return `<span class="badge ${tone}"><span class="dot" style="background:${color}">${icon}</span>${v}</span>`; };
const sideTag = side => `<span class="tag ${side}">${side === 'short' ? '▼ Short' : '▲ Buy'}</span>`;
const columns = () => [
  ['id', '#'], ['name', 'Strategy', 'text'], ['rank', 'Verdict', 'text'], ['signals', 'Signals'],
  runOptions && timeframes.find(t => t.key === runOptions.tf)?.intraday ? ['signals_per_day', 'Per day'] : ['signals_per_month', 'Per month'],
  ['trades', 'Trades'], ['win_rate', 'Win % / Loss %'], ['avg_win', 'Avg win'], ['avg_loss', 'Avg loss'], ['avg_ret', 'Avg per trade'],
  ['profit_factor', 'Profit factor'], ['total_return', 'Total return'], ['max_drawdown', 'Max fall']];
let rowLimit = 100;

function compare(a, b) {
  if (sortKey === 'rank') {
    const x = RANK[a.verdict] ?? -1, y = RANK[b.verdict] ?? -1;
    return (x - y || (a.avg_ret ?? -1e9) - (b.avg_ret ?? -1e9)) * sortDir || a.id - b.id;
  }
  const x = a[sortKey], y = b[sortKey];
  if (x == null && y == null) return a.id - b.id;
  if (x == null) return 1;
  if (y == null) return -1;
  return (typeof x === 'string' ? x.localeCompare(y) : x - y) * sortDir;
}
function visibleRows() {
  const text = $('rFind').value.trim().toLowerCase(), group = $('rGroup').value, verdict = $('rVerdict').value, side = $('rSide').value;
  return [...results.values()].filter(r =>
    (!$('enough').checked || (r.status === 'ok' && r.trades >= 20))
    && (!group || r.group === group) && (!verdict || r.verdict === verdict) && (!side || r.side === side)
    && (!text || r.name.toLowerCase().includes(text))
  ).sort(compare);
}
let renderQueued = false;
function queueRender() {          // results arrive fast: redraw at most twice a second
  if (renderQueued) return;
  renderQueued = true;
  setTimeout(() => { renderQueued = false; render(); }, 500);
}
function render() {
  const cols = columns(), perKey = cols[4][0];
  $('thead').innerHTML = '<tr>' + cols.map(([k, t, c]) => `<th class="${c || ''}" data-k="${k}">${t}${k === sortKey ? (sortDir > 0 ? ' ▲' : ' ▼') : ''}</th>`).join('') + '</tr>';
  const rows = visibleRows();
  $('tbody').innerHTML = rows.slice(0, rowLimit).map(r => {
    const tags = `${sideTag(r.side)} <span class="tag" style="${hue(r.group)}">${esc(r.group)}</span>`;
    if (r.status !== 'ok') return `<tr><td>${r.id}</td><td class="text">${esc(r.name)} ${tags}</td><td class="text muted" colspan="11">Not tested. ${esc(r.reason)}</td></tr>`;
    const split = r.win_rate == null ? '-' : `${num(r.win_rate, 0)} / ${num(r.loss_rate, 0)}<span class="split"><i style="width:${r.win_rate}%;background:var(--s1)"></i><i style="width:${r.loss_rate}%;background:var(--neg)"></i></span>`;
    const pf = r.profit_factor == null ? (r.wins ? 'no losses' : '-') : num(r.profit_factor);
    const now = r.signal_now ? ` <b class="${r.side === 'short' ? 'down' : 'up'}">● ${r.side === 'short' ? 'Short' : 'Buy'} signal on last candle</b>` : '';
    const note = r.note ? `<span class="muted small"> ${esc(r.note)}</span>` : '';
    return `<tr class="pick ${r.id === selected ? 'sel' : ''}" data-id="${r.id}" tabindex="0"><td>${r.id}</td><td class="text"><b>${esc(r.name)}</b>${now}<div>${tags}${note}</div></td><td class="text">${badge(r.verdict)}</td>
      <td>${r.signals}</td><td>${num(r[perKey], perKey === 'signals_per_day' ? 2 : 1)}</td><td>${r.trades}</td><td>${split}</td>
      <td>${signed(r.avg_win)}</td><td>${signed(r.avg_loss)}</td><td>${signed(r.avg_ret, 2)}</td><td>${pf}</td>
      <td>${signed(r.total_return)}</td><td>${pct(r.max_drawdown)}</td></tr>`;
  }).join('');
  if (!rows.length && results.size) $('tbody').innerHTML = '<tr><td class="text muted" colspan="13">No result matches these filters.</td></tr>';
  $('rowText').textContent = results.size ? `${count(Math.min(rowLimit, rows.length))} of ${count(rows.length)} shown` : '';
  $('moreRows').classList.toggle('hidden', rows.length <= rowLimit);
  $('moreRows').textContent = `Show 200 more (${count(rows.length - rowLimit)} left)`;
  drawSummary();
}
function drawSummary() {
  const ok = [...results.values()].filter(r => r.status === 'ok');
  $('leadersBox').classList.toggle('hidden', !ok.length);
  if (!ok.length) { $('summary').innerHTML = ''; return; }
  const solid = ok.filter(r => r.trades >= 20);
  const best = key => solid.reduce((a, r) => (!a || r[key] > a[key]) ? r : a, null);
  const label = (r, key, fmt) => r ? `${fmt(r[key])} <div class="muted small">${esc(r.name)}, ${r.trades} trades</div>` : '- <div class="muted small">none has 20+ trades</div>';
  const nowBuy = ok.filter(r => r.signal_now && r.side !== 'short').length, nowShort = ok.filter(r => r.signal_now && r.side === 'short').length;
  $('summary').innerHTML =
    tile('Tested', count(ok.length)) +
    tile('Held up (20+ trades)', count(ok.filter(r => r.verdict === 'Held up').length)) +
    tile('Made money per trade', `${count(solid.filter(r => r.avg_ret > 0).length)} <small class="muted">of ${count(solid.length)}</small>`) +
    tile('Highest win rate', label(best('win_rate'), 'win_rate', v => num(v, 0) + '%')) +
    tile('Buy and hold, same period', signed(ok[0].buy_hold)) +
    tile('Signals on last candle', `<span class="up">${nowBuy} buy</span> · <span class="down">${nowShort} short</span>`);
  const top = solid.slice().sort((a, b) => b.avg_ret - a.avg_ret).slice(0, 5);
  $('leaders').innerHTML = top.map((r, i) => `<button type="button" class="leader" data-id="${r.id}"><span class="medal">${i + 1}</span>${sideTag(r.side)} <span class="tag" style="${hue(r.group)}">${esc(r.group)}</span>
    <strong>${esc(r.name)}</strong><em>${signed(r.avg_ret, 2)}</em> <span class="muted small">per trade · ${r.trades} trades · ${num(r.win_rate, 0)}% won</span></button>`).join('')
    || '<div class="muted">No strategy has 20 or more trades in this period. Choose a longer period or a smaller candle size.</div>';
  drawByGroup(ok);
}
function drawByGroup(ok) {
  $('byGroup').innerHTML = GROUPS.map(([g, icon]) => {
    const list = ok.filter(r => r.group === g);
    if (!list.length) return '';
    const solid = list.filter(r => r.trades >= 20), won = solid.filter(r => r.avg_ret > 0).length;
    const best = solid.reduce((a, r) => (!a || r.avg_ret > a.avg_ret) ? r : a, null);
    return `<button type="button" class="groupcard ${$('rGroup').value === g ? 'on' : ''}" style="${hue(g)}" data-group="${esc(g)}">
      <b>${icon} ${esc(g)}</b><span class="meter"><i style="width:${solid.length ? 100 * won / solid.length : 0}%"></i></span>
      <span class="small">${solid.length ? `${won} of ${solid.length} made money` : 'none has 20+ trades'} <span class="muted">· ${list.length} tested</span></span>
      <span class="muted small">${best ? `Best: ${esc(best.name)} ${signed(best.avg_ret, 2)}` : '&nbsp;'}</span></button>`;
  }).join('');
}
$('thead').onclick = e => {
  const k = e.target.closest('th')?.dataset.k; if (!k) return;
  sortDir = k === sortKey ? -sortDir : (k === 'id' || k === 'name' ? 1 : -1);
  sortKey = k; render();
};
for (const id of ['enough', 'rGroup', 'rVerdict', 'rSide']) $(id).onchange = () => { rowLimit = 100; render(); };
$('rFind').oninput = () => { rowLimit = 100; render(); };
$('moreRows').onclick = () => { rowLimit += 200; render(); };
$('byGroup').onclick = e => {
  const g = e.target.closest('[data-group]')?.dataset.group; if (!g) return;
  $('rGroup').value = $('rGroup').value === g ? '' : g;
  rowLimit = 100; render();
};
$('tbody').onclick = e => { const tr = e.target.closest('tr.pick'); if (tr) openDetail(+tr.dataset.id); };
$('tbody').onkeydown = e => { if (e.key === 'Enter') $('tbody').onclick(e); };
$('leaders').onclick = e => { const b = e.target.closest('[data-id]'); if (b) openDetail(+b.dataset.id); };
$('csv').onclick = () => {
  if (!runOptions) return;
  const keys = ['id', 'name', 'group', 'side', 'style', 'status', 'signals', 'signals_per_day', 'signals_per_month', 'trades', 'trades_per_month', 'wins', 'losses', 'win_rate', 'loss_rate', 'avg_win', 'avg_loss', 'avg_ret', 'avg_r', 'profit_factor', 'total_return', 'sized_return', 'max_drawdown', 'avg_hold', 'verdict', 'reason'];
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
  const s = d.series, short = d.side === 'short';
  const [open, close] = short ? ['Short', 'Cover'] : ['Buy', 'Sell'];
  const mark = short ? ['▼', '▲'] : ['▲', '▼'], tone = short ? ['var(--s2)', 'var(--s3)'] : ['var(--s3)', 'var(--s2)'];
  box.innerHTML = `<div class="head"><h2 class="grow">${d.id}. ${esc(d.name)}</h2>${sideTag(d.side)}<span class="tag" style="${hue(d.group)}">${esc(d.group)}</span>${badge(d.verdict)}</div>
    ${d.note ? `<div class="muted small">${esc(d.note)}</div>` : ''}
    ${short && d.style === 'swing' ? '<div class="notice">This holds a short position overnight. In the NSE cash market that is not allowed: it needs stock futures, whose costs and lot sizes are not included here.</div>' : ''}
    <div class="rulebox"><div class="b"><b>${open} when</b>${esc(d.buy)}</div><div class="s"><b>Stop loss</b>${esc(d.stop)}</div><div class="t"><b>${close} / target</b>${esc(d.sell)}</div></div>
    <div class="tiles">${tile('Won / lost', d.wins + ' / ' + d.losses)}${tile('Average result in R', num(d.avg_r))}${tile('Average candles held', num(d.avg_hold, 1))}
      ${tile('Return risking 1% per trade', signed(d.sized_return))}${part('Earlier 70% of period', d.earlier)}${part('Later 30% of period', d.later)}</div>
    <h3>Where it ${short ? 'sold short and covered' : 'bought and sold'}${d.intraday ? ' (300 candles up to the latest trade)' : ''}</h3>
    <div class="legend"><span><i class="key" style="background:var(--s1)"></i>Close</span><span><span style="color:${tone[0]}">${mark[0]}</span> ${open}</span><span><span style="color:${tone[1]}">${mark[1]}</span> ${close}</span></div><div class="chart" id="dPrice"></div>
    <h3>Return over time: strategy against buy and hold</h3>
    <div class="legend"><span><i class="key" style="background:var(--s1)"></i>Strategy</span><span><i class="key" style="background:var(--s2)"></i>Buy and hold</span></div><div class="chart" id="dEquity"></div>
    <h3>How many times the ${open.toLowerCase()} condition came each ${per} (latest ${d.activity.length} ${per}s)</h3><div class="chart" id="dActivity"></div>
    <h3>Trades (${d.trade_total.toLocaleString('en-IN')}${d.trade_total > d.trade_list.length ? `, latest ${d.trade_list.length} shown` : ''})</h3>
    <div class="scroll" style="max-height:360px"><table><thead><tr><th class="text">${short ? 'Shorted' : 'Bought'}</th><th>Price</th><th>Stop</th><th class="text">${short ? 'Covered' : 'Sold'}</th><th>Price</th><th class="text">Why</th><th>Result</th><th>R</th></tr></thead><tbody>${
      d.trade_list.slice().reverse().map(t => `<tr><td class="text">${t.entry_date}</td><td>${num(t.entry)}</td><td>${num(t.stop)}</td><td class="text">${t.open ? '-' : t.exit_date}</td><td>${num(t.exit)}</td><td class="text">${esc(t.reason)}${t.half_booked ? ' (half booked at 2R)' : ''}</td><td>${signed(t.ret, 2)}</td><td>${num(t.r)}</td></tr>`).join('') || '<tr><td class="text muted" colspan="8">No trades in this period.</td></tr>'
    }</tbody></table></div>`;
  const entryType = short ? 'sell' : 'buy', exitType = short ? 'buy' : 'sell';
  lineChart($('dPrice'), d.price.dates, [{name: 'Close', color: 'var(--s1)', values: d.price.close}], {
    fmt: v => num(v, 0),
    markers: d.trade_list.flatMap(t => [{date: t.entry_date, price: t.entry, type: entryType, label: open},
      ...(t.open ? [] : [{date: t.exit_date, price: t.exit, type: exitType, label: close}])])});
  lineChart($('dEquity'), s.dates, [{name: 'Strategy', color: 'var(--s1)', values: s.strategy}, {name: 'Buy and hold', color: 'var(--s2)', values: s.hold}], {height: 220, fmt: v => num(v, 0) + '%'});
  barChart($('dActivity'), d.activity);
}

/* ---------- start ---------- */
$('quick').innerHTML = ['RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'SBIN', 'TATASTEEL'].map(s => `<button data-s="${s}.NS">${s}</button>`).join('');
$('quick').onclick = e => { if (e.target.dataset.s) loadStock(e.target.dataset.s); };
let resizing;
window.onresize = () => { clearTimeout(resizing); resizing = setTimeout(() => { if (stock) drawPrice(); }, 200); };
Promise.all([api('/api/strategies'), api('/api/timeframes')]).then(([list, frames]) => {
  strategies = list; timeframes = frames;
  buildFamilies();
  chosen = new Set(list.filter(PRESETS[0][2]).map(s => s.id));       // start with the classic set
  const days = list.filter(s => s.style === 'day').length;
  $('find').placeholder = `🔍 Search all ${count(list.length)}: breakout, VWAP, RSI, hammer...`;
  $('heroPills').innerHTML = [`${count(list.length)} strategies`, `${count(days)} day trading`, `${count(list.length - days)} swing`, 'Buy and short', `${frames.length} candle sizes`]
    .map(t => `<span>${t}</span>`).join('');
  drawTimeframes(); drawLibrary(); describePeriod();
}).catch(e => $('stockStatus').textContent = e.message);
