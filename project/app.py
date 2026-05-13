"""
Sports Betting Outcome Predictor — Flask API
---------------------------------------------
Endpoints:
  GET  /              -> Serves the frontend
  GET  /api/stats     -> Dataset + model performance stats
  POST /api/predict   -> Predict outcome given sport + odds
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train import FEATURE_COLS, SPORTS, build_features

MODEL_DIR = Path("model")
DATA_PATH = "sports_betting_predictive_analysis.csv"

app = Flask(__name__)

# Load model and metadata once at startup
with open(MODEL_DIR / "model.pkl", "rb") as f:
    MODEL = pickle.load(f)
with open(MODEL_DIR / "metadata.json") as f:
    METADATA = json.load(f)

CLASS_NAMES = ["Home Win", "Away Win", "Draw"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stats")
def stats():
    """Return dataset summary and model performance for the UI."""
    df = pd.read_csv(DATA_PATH)
    sport_counts = df["Sport"].value_counts().to_dict()

    # Outcome distribution (using team-name comparison)
    actual_is_home = df["Actual_Winner"] == df["Home_Team"]
    actual_is_away = df["Actual_Winner"] == df["Away_Team"]
    home_pct = float(actual_is_home.mean())
    away_pct = float(actual_is_away.mean())
    draw_pct = 1.0 - home_pct - away_pct

    return jsonify({
        "total_matches": int(len(df)),
        "sport_counts": {k: int(v) for k, v in sport_counts.items()},
        "outcome_distribution": {
            "Home Win": round(home_pct, 4),
            "Away Win": round(away_pct, 4),
            "Draw": round(draw_pct, 4),
        },
        "model_name": METADATA["best_model"],
        "model_accuracy": METADATA["test_accuracy"],
        "baselines": {
            "dataset_prediction": METADATA["baseline_dataset_prediction"],
            "always_favorite": METADATA["baseline_favorite_pick"],
        },
        "all_models": METADATA["all_results"],
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict outcome from sport + odds.

    Expected JSON body:
      {
        "sport": "Football",
        "home_odds": 1.85,
        "away_odds": 3.40,
        "draw_odds": 3.20    // optional for Tennis
      }
    """
    data = request.get_json(force=True)

    sport = data.get("sport")
    if sport not in SPORTS:
        return jsonify({"error": f"sport must be one of {SPORTS}"}), 400

    try:
        home_odds = float(data["home_odds"])
        away_odds = float(data["away_odds"])
    except (KeyError, ValueError, TypeError):
        return jsonify({"error": "home_odds and away_odds must be numbers"}), 400

    draw_odds = data.get("draw_odds")
    if draw_odds in (None, ""):
        draw_odds = np.nan
    else:
        try:
            draw_odds = float(draw_odds)
        except ValueError:
            return jsonify({"error": "draw_odds must be a number"}), 400

    if home_odds <= 1.0 or away_odds <= 1.0:
        return jsonify({"error": "Decimal odds must be greater than 1.0"}), 400

    # Build a single-row dataframe and run feature engineering
    row = pd.DataFrame([{
        "Sport": sport,
        "Home_Team_Odds": home_odds,
        "Away_Team_Odds": away_odds,
        "Draw_Odds": draw_odds,
    }])
    feats = build_features(row)[FEATURE_COLS]

    proba = MODEL.predict_proba(feats)[0]
    pred_idx = int(np.argmax(proba))

    return jsonify({
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": float(proba[pred_idx]),
        "probabilities": {
            "Home Win": float(proba[0]),
            "Away Win": float(proba[1]),
            "Draw": float(proba[2]),
        },
        "implied_probabilities": {
            "Home Win": round(float(feats["prob_home"].iloc[0]), 4),
            "Away Win": round(float(feats["prob_away"].iloc[0]), 4),
            "Draw": round(float(feats["prob_draw"].iloc[0]), 4),
        },
        "bookmaker_margin": round(float(feats["overround"].iloc[0]) - 1.0, 4),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
