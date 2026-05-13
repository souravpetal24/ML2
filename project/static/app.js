// ---------- Date stamp ----------
document.getElementById('dateStamp').textContent =
  new Date().toLocaleDateString('en-US', { month: 'short', day: '2-digit', year: 'numeric' }).toUpperCase();

// ---------- Sport tabs ----------
const tabs = document.querySelectorAll('.sport-tab');
const sportInput = document.getElementById('sport');
const drawInput = document.getElementById('draw_odds');
const drawHint = document.getElementById('drawHint');

tabs.forEach(tab => {
  tab.addEventListener('click', () => {
    tabs.forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    const sport = tab.dataset.sport;
    sportInput.value = sport;

    // Tennis has no draws — disable the draw input
    if (sport === 'Tennis') {
      drawInput.disabled = true;
      drawInput.value = '';
      drawHint.textContent = 'N/A';
    } else {
      drawInput.disabled = false;
      if (!drawInput.value) drawInput.value = '3.20';
      drawHint.textContent = 'Decimal';
    }
  });
});

// ---------- Prediction form ----------
const form = document.getElementById('predictForm');
const card = document.getElementById('predictionCard');

form.addEventListener('submit', async (e) => {
  e.preventDefault();

  const payload = {
    sport: sportInput.value,
    home_odds: parseFloat(document.getElementById('home_odds').value),
    away_odds: parseFloat(document.getElementById('away_odds').value),
    draw_odds: drawInput.disabled ? null : parseFloat(drawInput.value || '0'),
  };

  card.innerHTML = `<div class="card-empty"><div class="empty-mark">⟳</div><p>Running forecast…</p></div>`;

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      card.innerHTML = `<div class="card-empty"><div class="empty-mark">!</div><p>${data.error}</p></div>`;
      return;
    }
    renderPrediction(data);
  } catch (err) {
    card.innerHTML = `<div class="card-empty"><div class="empty-mark">!</div><p>Request failed: ${err.message}</p></div>`;
  }
});

function renderPrediction(data) {
  const probs = data.probabilities;
  const impl = data.implied_probabilities;
  const order = ['Home Win', 'Away Win', 'Draw'];
  const classMap = { 'Home Win': 'home', 'Away Win': 'away', 'Draw': 'draw' };

  const barsHTML = order.map(key => {
    const isWinner = key === data.prediction;
    const pct = (probs[key] * 100).toFixed(1);
    return `
      <div class="bar-row ${isWinner ? 'winner' : ''}">
        <div class="bar-label">${key}</div>
        <div class="bar-track">
          <div class="bar-fill ${classMap[key]}" style="width: ${pct}%"></div>
        </div>
        <div class="bar-value">${pct}%</div>
      </div>
    `;
  }).join('');

  const marginPct = (data.bookmaker_margin * 100).toFixed(2);
  const implFav = Object.entries(impl).sort((a, b) => b[1] - a[1])[0];

  card.innerHTML = `
    <div class="result-header">Forecast · ${sportInput.value}</div>
    <div class="result-headline">${data.prediction}</div>
    <div class="result-confidence">${(data.confidence * 100).toFixed(1)}% MODEL CONFIDENCE</div>
    <div class="bars">${barsHTML}</div>
    <div class="aux-stats">
      <div class="aux-stat">
        <span class="k">Market favorite</span>
        <span class="v">${implFav[0]}</span>
      </div>
      <div class="aux-stat">
        <span class="k">Market implied</span>
        <span class="v">${(implFav[1] * 100).toFixed(1)}%</span>
      </div>
      <div class="aux-stat">
        <span class="k">Bookmaker margin</span>
        <span class="v">${marginPct}%</span>
      </div>
      <div class="aux-stat">
        <span class="k">Model vs market</span>
        <span class="v">${data.prediction === implFav[0] ? 'Agrees' : 'Differs'}</span>
      </div>
    </div>
  `;
}

// ---------- Stats dashboard ----------
async function loadStats() {
  try {
    const res = await fetch('/api/stats');
    const s = await res.json();

    const grid = document.getElementById('statsGrid');

    // Outcome distribution → donut
    const od = s.outcome_distribution;
    const total = od['Home Win'] + od['Away Win'] + od['Draw'];
    const colors = { 'Home Win': '#ff5a1f', 'Away Win': '#6ab0d1', 'Draw': '#ffd166' };
    const C = 2 * Math.PI * 70;
    let offset = 0;
    const segs = ['Home Win', 'Away Win', 'Draw'].map(key => {
      const frac = od[key] / total;
      const len = frac * C;
      const seg = `<circle r="70" cx="80" cy="80" stroke="${colors[key]}" stroke-dasharray="${len} ${C - len}" stroke-dashoffset="${-offset}"></circle>`;
      offset += len;
      return seg;
    }).join('');
    const legend = ['Home Win', 'Away Win', 'Draw'].map(key => `
      <div class="legend-row">
        <div class="dot" style="background:${colors[key]}"></div>
        <div class="name">${key}</div>
        <div class="pct">${(od[key] * 100).toFixed(1)}%</div>
      </div>
    `).join('');

    // Sport counts (sorted desc)
    const sportEntries = Object.entries(s.sport_counts).sort((a, b) => b[1] - a[1]);
    const maxCount = Math.max(...sportEntries.map(e => e[1]));
    const sportBars = sportEntries.map(([name, count], i) => {
      const pct = (count / maxCount) * 100;
      return `
        <div class="sport-bar-row">
          <span>${name}</span>
          <div class="sport-bar-track">
            <div class="sport-bar-fill" data-rank="${i + 1}" style="width: ${pct}%">
              ${name.slice(0,3).toUpperCase()}
            </div>
          </div>
          <span class="count">${count}</span>
        </div>
      `;
    }).join('');

    grid.innerHTML = `
      <div class="stat-card span-3">
        <div class="stat-label">Total Matches</div>
        <div class="stat-value">${s.total_matches}</div>
        <div class="stat-sub">Across five sports, drawn from real-style synthetic data.</div>
      </div>
      <div class="stat-card span-3">
        <div class="stat-label">Best Model Accuracy</div>
        <div class="stat-value">${(s.model_accuracy * 100).toFixed(1)}<span class="unit">%</span></div>
        <div class="stat-sub">${s.model_name} on a 20% hold-out.</div>
      </div>
      <div class="stat-card span-6">
        <div class="stat-label">Outcome Distribution</div>
        <div class="donut-wrap">
          <div class="donut">
            <svg viewBox="0 0 160 160">
              <circle class="track" r="70" cx="80" cy="80"></circle>
              ${segs}
            </svg>
          </div>
          <div class="donut-legend">${legend}</div>
        </div>
      </div>
      <div class="stat-card span-12">
        <div class="stat-label">Matches by Sport</div>
        <div class="sport-bars">${sportBars}</div>
      </div>
    `;

    // Models board
    const board = document.getElementById('modelsBoard');
    const allRows = [
      ...Object.entries(s.all_models).map(([name, acc]) => ({ name, acc, baseline: false })),
      { name: 'Always pick favorite (baseline)', acc: s.baselines.always_favorite, baseline: true },
      { name: 'Dataset Predicted_Winner (baseline)', acc: s.baselines.dataset_prediction, baseline: true },
    ].sort((a, b) => b.acc - a.acc);

    const maxAcc = Math.max(...allRows.map(r => r.acc));
    board.innerHTML = allRows.map((r, i) => `
      <div class="model-row ${r.baseline ? 'baseline' : ''}">
        <span class="rank">${String(i + 1).padStart(2, '0')}</span>
        <span class="name">${r.name}${i === 0 ? '<span class="tag">BEST</span>' : ''}</span>
        <div class="model-bar-track"><div class="model-bar-fill" style="width: ${(r.acc / maxAcc) * 100}%"></div></div>
        <span class="acc">${(r.acc * 100).toFixed(1)}%</span>
      </div>
    `).join('');

  } catch (err) {
    console.error('Failed to load stats:', err);
  }
}

loadStats();
