# ODDSCAST — Sports Betting Outcome Predictor

A complete machine-learning project that predicts the outcome of a sports match
(**Home Win / Away Win / Draw**) from the bookmaker's decimal odds, with a
polished editorial-style web frontend.

Built on a dataset of **1,369 matches** across five sports — Football, Basketball,
Baseball, Hockey, and Tennis.

---

## What's inside

```
project/
├── train.py                              # Trains the model, saves it to model/
├── app.py                                # Flask API serving predictions + stats
├── requirements.txt
├── sports_betting_predictive_analysis.csv
├── model/
│   ├── model.pkl                         # Trained classifier (created by train.py)
│   └── metadata.json                     # Performance metrics + feature names
├── templates/
│   └── index.html                        # Frontend page
└── static/
    ├── style.css                         # Editorial dark theme
    └── app.js                            # Form logic + dashboard rendering
```

---

## The ML pipeline

### Target
Outcome class derived from `Actual_Winner`:
- `0` → Home Win (`Actual_Winner == Home_Team`)
- `1` → Away Win (`Actual_Winner == Away_Team`)
- `2` → Draw (neither)

### Features (engineered in `train.py`)
Decimal odds carry the bulk of the predictive signal, so feature engineering
focuses on extracting clean probability estimates from them:

| Feature | Description |
|---|---|
| `Home_Team_Odds`, `Away_Team_Odds`, `Draw_Odds` | Raw decimal odds (Tennis draw filled with 999) |
| `imp_home`, `imp_away`, `imp_draw` | Implied probability = 1 / odds |
| `overround` | Sum of implied probs (bookmaker's margin proxy) |
| `prob_home`, `prob_away`, `prob_draw` | Margin-normalized probabilities |
| `fav_gap` | `|prob_home − prob_away|` — match imbalance |
| `sport_*` (5 one-hot) | Categorical sport flag |

### Models compared
- **Logistic Regression** (with StandardScaler)
- **Random Forest** (300 trees, max_depth=8)
- **Gradient Boosting** (200 trees, depth 3, lr=0.05)

The best model on the held-out 20% test set is saved to `model/model.pkl`.

### Baselines reported in the UI
- The dataset's own `Predicted_Winner` column
- A naïve "always pick the favorite by lowest odds" strategy

---

## Setup & run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (creates model/model.pkl + model/metadata.json)
python train.py

# 3. Start the web app
python app.py

# 4. Open http://localhost:5000 in your browser
```

---

## API reference

### `GET /api/stats`
Returns dataset summary and model performance for the dashboard.

### `POST /api/predict`
Body:
```json
{
  "sport": "Football",
  "home_odds": 1.85,
  "away_odds": 3.40,
  "draw_odds": 3.20
}
```

Response:
```json
{
  "prediction": "Home Win",
  "confidence": 0.51,
  "probabilities": { "Home Win": 0.51, "Away Win": 0.34, "Draw": 0.15 },
  "implied_probabilities": { "Home Win": 0.56, "Away Win": 0.30, "Draw": 0.13 },
  "bookmaker_margin": 0.0612
}
```

---

## A note on realism

This dataset has the predicted/actual winner agreeing only **~44% of the time**,
suggesting it's largely synthetic and noisy. Real betting markets achieve higher
accuracy on favorites but rarely beat market-implied probabilities by much —
so model accuracy in the low 40s is appropriate here and an honest result.

The interesting questions to extend this project with:
1. Calibration — are 70% confidence predictions actually right 70% of the time?
2. Profit simulation — does a small accuracy edge translate to positive ROI given the bookmaker margin?
3. Sport-specific models — train a separate model per sport and compare.
4. Adding real historical data (e.g. football-data.co.uk) to actually beat baselines.

---

## Tech stack
- **Backend**: Flask, scikit-learn, pandas, numpy
- **Frontend**: Vanilla HTML/CSS/JS, Fraunces + JetBrains Mono + Inter Tight (Google Fonts)
