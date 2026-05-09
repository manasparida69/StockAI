/* ===================================================================
   StockAI Dashboard – app.js
   Talks to the Flask API on http://localhost:5000
=================================================================== */

// Auto-detect API base: same origin when deployed, localhost in dev
const API = window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1'
  ? 'http://localhost:5000/api'
  : `${window.location.origin}/api`;

// ── State ──────────────────────────────────────────────────────────
let priceChartInst = null;
let predChartInst  = null;
let r2ChartInst    = null;
let compareChartInst = null;
let currentData    = null;
let currentPeriod  = '1M';

// ── Nav Routing ────────────────────────────────────────────────────
document.querySelectorAll('.nav-link').forEach(link => {
  link.addEventListener('click', e => {
    e.preventDefault();
    const section = link.dataset.section;
    showSection(section);
    document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
    link.classList.add('active');
  });
});

function showSection(section) {
  document.getElementById('results-section').classList.add('hidden');
  document.getElementById('compare-section').classList.add('hidden');
  document.getElementById('about-section').classList.add('hidden');

  if (section === 'compare') {
    document.getElementById('compare-section').classList.remove('hidden');
  } else if (section === 'about') {
    document.getElementById('about-section').classList.remove('hidden');
  }
  // 'predict' shows results only after a search
}

// ── Quick Search ───────────────────────────────────────────────────
function quickSearch(symbol) {
  document.getElementById('symbol-input').value = symbol;
  runPrediction();
}

// ── Main Prediction Flow ───────────────────────────────────────────
async function runPrediction() {
  const raw    = document.getElementById('symbol-input').value.trim().toUpperCase();
  const symbol = raw.replace(/[^A-Z.^-]/g, '');
  if (!symbol) { showError('Please enter a ticker symbol.'); return; }

  setLoading(true);
  hideError();
  showSection('predict');
  document.getElementById('nav-predict').classList.add('active');
  document.querySelectorAll('.nav-link').forEach(l => {
    if (l.dataset.section !== 'predict') l.classList.remove('active');
  });

  try {
    const data = await fetchJSON(`${API}/predict/${symbol}`);
    currentData = data;
    currentPeriod = '1M';
    document.querySelectorAll('.period-btn').forEach((b,i) => {
      b.classList.toggle('active', i === 0);
    });
    renderResults(data);
    document.getElementById('results-section').classList.remove('hidden');
    document.getElementById('results-section').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (err) {
    showError(err.message || 'Failed to fetch data. Is the Flask server running?');
  } finally {
    setLoading(false);
  }
}

// Enter key support
document.getElementById('symbol-input').addEventListener('keydown', e => {
  if (e.key === 'Enter') runPrediction();
});

// ── Render Results ─────────────────────────────────────────────────
function renderResults(data) {
  // Header
  document.getElementById('res-symbol').textContent = data.symbol;
  document.getElementById('res-name').textContent   = `${data.symbol} · Yahoo Finance`;

  const price  = data.current_price;
  const change = data.price_change;
  const pct    = data.pct_change;
  document.getElementById('res-price').textContent  = `$${price.toFixed(2)}`;
  const changeEl = document.getElementById('res-change');
  const up       = change >= 0;
  changeEl.textContent  = `${up?'+':''}${change.toFixed(2)} (${up?'+':''}${pct.toFixed(2)}%)`;
  changeEl.className    = 'price-change ' + (up ? 'price-up' : 'price-down');

  document.getElementById('res-forecast').textContent   = `$${data.next_day_price.toFixed(2)}`;
  document.getElementById('res-best-model').textContent = `Best: ${data.best_model}`;

  // KPIs
  const ind = data.indicators;
  document.getElementById('kpi-rsi').textContent  = ind.rsi.toFixed(1);
  document.getElementById('kpi-rsi').className    = 'kpi-value ' +
    (ind.rsi > 70 ? 'price-down' : ind.rsi < 30 ? 'price-up' : '');
  document.getElementById('kpi-rsi-hint').textContent =
    ind.rsi > 70 ? 'Overbought' : ind.rsi < 30 ? 'Oversold' : 'Neutral';

  document.getElementById('kpi-macd').textContent = ind.macd.toFixed(3);
  document.getElementById('kpi-macd').className   = 'kpi-value ' + (ind.macd >= 0 ? 'price-up' : 'price-down');

  document.getElementById('kpi-ma').textContent   =
    `${ind.ma_7.toFixed(0)} / ${ind.ma_21.toFixed(0)} / ${ind.ma_50.toFixed(0)}`;

  document.getElementById('kpi-vol').textContent  = ind.volatility.toFixed(2);

  // Charts
  renderPriceChart(data.history, '1M');
  renderPredChart(data);
  renderR2Chart(data);
}

// ── Price Chart ────────────────────────────────────────────────────
function renderPriceChart(history, period) {
  const sliced = sliceByPeriod(history, period);
  const labels = sliced.map(d => d.date);
  const prices = sliced.map(d => d.close);
  const ma7    = sliced.map(d => d.ma_7);
  const ma21   = sliced.map(d => d.ma_21);
  const ma50   = sliced.map(d => d.ma_50);

  if (priceChartInst) priceChartInst.destroy();

  const ctx = document.getElementById('priceChart').getContext('2d');
  const grad = ctx.createLinearGradient(0, 0, 0, 400);
  grad.addColorStop(0, 'rgba(108,99,255,0.35)');
  grad.addColorStop(1, 'rgba(108,99,255,0)');

  priceChartInst = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Close',
          data: prices, fill: true, backgroundColor: grad,
          borderColor: '#6c63ff', borderWidth: 2,
          pointRadius: 0, tension: 0.4,
        },
        {
          label: 'MA 7',
          data: ma7, fill: false,
          borderColor: '#00d4ff', borderWidth: 1.5,
          pointRadius: 0, tension: 0.4, borderDash: [4,4],
        },
        {
          label: 'MA 21',
          data: ma21, fill: false,
          borderColor: '#ffd166', borderWidth: 1.5,
          pointRadius: 0, tension: 0.4, borderDash: [4,4],
        },
        {
          label: 'MA 50',
          data: ma50, fill: false,
          borderColor: '#ff6b6b', borderWidth: 1.5,
          pointRadius: 0, tension: 0.4, borderDash: [4,4],
        },
      ]
    },
    options: chartOptions('Price (USD)')
  });
}

// ── Prediction vs Actual Chart ─────────────────────────────────────
function renderPredChart(data) {
  if (predChartInst) predChartInst.destroy();
  const ctx     = document.getElementById('predChart').getContext('2d');
  const labels  = data.dates;
  const actual  = data.actual;
  const bestPred = data.models[data.best_model].predictions;

  predChartInst = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Actual',
          data: actual, fill: false,
          borderColor: '#00e096', borderWidth: 2,
          pointRadius: 0, tension: 0.4,
        },
        {
          label: `Predicted (${data.best_model})`,
          data: bestPred, fill: false,
          borderColor: '#6c63ff', borderWidth: 2,
          pointRadius: 0, tension: 0.4, borderDash: [5,3],
        },
      ]
    },
    options: chartOptions('Price (USD)')
  });
}

// ── R² Bar Chart ───────────────────────────────────────────────────
function renderR2Chart(data) {
  if (r2ChartInst) r2ChartInst.destroy();
  const ctx     = document.getElementById('r2Chart').getContext('2d');
  const models  = Object.keys(data.models);
  const r2s     = models.map(m => data.models[m].r2);
  const colors  = models.map(m =>
    m === data.best_model ? '#6c63ff' : 'rgba(108,99,255,0.35)'
  );

  r2ChartInst = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: models.map(m => m.replace(' Regression','').replace(' Boosting','Boost')),
      datasets: [{
        label: 'R² Score',
        data: r2s,
        backgroundColor: colors,
        borderRadius: 6,
        borderSkipped: false,
      }]
    },
    options: {
      ...chartOptions('R² Score'),
      scales: {
        x: { ticks: { color: '#64748b', font: { size: 10 } }, grid: { display: false } },
        y: {
          min: 0, max: 1,
          ticks: { color: '#64748b', stepSize: 0.2 },
          grid: { color: 'rgba(255,255,255,.05)' }
        }
      }
    }
  });

  // Model table
  const table = document.getElementById('model-table');
  table.innerHTML = models.map(m => `
    <div class="model-row">
      <span class="model-row-name">${m} ${m === data.best_model ? '<span class="best-badge">BEST</span>' : ''}</span>
      <span class="model-row-r2">R²&nbsp;${data.models[m].r2}</span>
      <span class="model-row-rmse">±${data.models[m].rmse}</span>
    </div>
  `).join('');
}

// ── Period Switch ──────────────────────────────────────────────────
function setPeriod(btn, period) {
  document.querySelectorAll('.period-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  currentPeriod = period;
  if (currentData?.history) renderPriceChart(currentData.history, period);
}

function sliceByPeriod(history, period) {
  const days = { '1M': 21, '3M': 63, '6M': 126, '1Y': 252 };
  const n = days[period] ?? 252;
  return history.slice(-n);
}

// ── Compare Flow ───────────────────────────────────────────────────
async function runCompare() {
  const raw     = document.getElementById('compare-input').value.trim();
  const symbols = raw.split(',').map(s => s.trim().toUpperCase()).filter(Boolean);
  if (!symbols.length) return;

  document.getElementById('compare-cards').innerHTML =
    symbols.map(() => `<div class="compare-card skeleton" style="height:130px;"></div>`).join('');

  try {
    const data = await fetchJSON(`${API}/compare?symbols=${symbols.join(',')}`);
    renderCompare(data);
  } catch (err) {
    showError('Compare failed: ' + err.message);
  }
}

function renderCompare(data) {
  const cards = document.getElementById('compare-cards');
  cards.innerHTML = Object.entries(data).map(([sym, info]) => {
    if (info.error) return `<div class="compare-card"><div class="cc-ticker">${sym}</div><div style="color:var(--red);font-size:.85rem;margin-top:.5rem">${info.error}</div></div>`;
    const up = info.total_return >= 0;
    return `
      <div class="compare-card">
        <div class="cc-ticker">${sym}</div>
        <div class="cc-price">$${info.current_price.toFixed(2)}</div>
        <div class="cc-return ${up ? 'up' : 'down'}">${up?'+':''}${info.total_return.toFixed(2)}% YTD</div>
      </div>`;
  }).join('');

  // Normalized returns chart
  const validData = Object.entries(data).filter(([,v]) => !v.error && v.prices?.length);
  if (!validData.length) return;

  document.getElementById('compare-chart-card').style.display = 'block';
  if (compareChartInst) compareChartInst.destroy();

  const palette = ['#6c63ff','#00d4ff','#00e096','#ffd166','#ff6b6b','#f72585'];
  const datasets = validData.map(([sym, info], i) => {
    const base = info.prices[0].close;
    return {
      label: sym,
      data: info.prices.map(p => ({ x: p.date, y: +((p.close / base - 1) * 100).toFixed(2) })),
      borderColor: palette[i % palette.length],
      borderWidth: 2, fill: false, pointRadius: 0, tension: 0.4,
    };
  });

  compareChartInst = new Chart(
    document.getElementById('compareChart').getContext('2d'),
    {
      type: 'line',
      data: { datasets },
      options: {
        ...chartOptions('Return (%)'),
        parsing: false,
        scales: {
          x: { type:'category', ticks:{ color:'#64748b', maxTicksLimit:8, font:{size:10} }, grid:{color:'rgba(255,255,255,.04)'} },
          y: { ticks:{ color:'#64748b', callback: v => v+'%' }, grid:{ color:'rgba(255,255,255,.05)' } }
        }
      }
    }
  );
}

// ── Chart Base Options ─────────────────────────────────────────────
function chartOptions(yLabel = '') {
  return {
    responsive: true,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: {
        labels: { color: '#94a3b8', font: { size: 11 }, boxWidth: 16, padding: 16 }
      },
      tooltip: {
        backgroundColor: 'rgba(15,22,41,.95)',
        titleColor: '#e2e8f0', bodyColor: '#94a3b8',
        borderColor: 'rgba(108,99,255,.4)', borderWidth: 1,
        padding: 10,
        callbacks: {
          label: ctx => ` ${ctx.dataset.label}: ${typeof ctx.parsed.y === 'number' ? ctx.parsed.y.toFixed(2) : ctx.parsed.y}`
        }
      }
    },
    scales: {
      x: {
        type: 'category',
        ticks: { color: '#64748b', maxTicksLimit: 8, font: { size: 10 } },
        grid: { color: 'rgba(255,255,255,.04)' }
      },
      y: {
        ticks: { color: '#64748b', font: { size: 10 } },
        grid: { color: 'rgba(255,255,255,.05)' },
        title: { display: !!yLabel, text: yLabel, color: '#64748b', font: { size: 11 } }
      }
    }
  };
}

// ── Helpers ────────────────────────────────────────────────────────
async function fetchJSON(url) {
  const res = await fetch(url);
  const json = await res.json();
  if (!res.ok) throw new Error(json.error || `HTTP ${res.status}`);
  return json;
}

function setLoading(on) {
  document.getElementById('btn-text').textContent    = on ? 'Analyzing…' : 'Analyze Stock';
  document.getElementById('btn-spinner').classList.toggle('hidden', !on);
  document.getElementById('predict-btn').disabled   = on;
}

function showError(msg) {
  const b = document.getElementById('error-banner');
  document.getElementById('error-text').textContent = '⚠️ ' + msg;
  b.classList.remove('hidden');
}
function hideError() {
  document.getElementById('error-banner').classList.add('hidden');
}
