"""
Sports Betting Outcome Predictor — Training Script
---------------------------------------------------
Trains classifiers on the sports betting dataset to predict
match outcomes (Home Win / Away Win / Draw) from betting odds.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = "sports_betting_predictive_analysis.csv"
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

SPORTS = ["Basketball", "Baseball", "Tennis", "Hockey", "Football"]


# ----------------------------- Feature engineering -----------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw odds into modelling features."""
    df = df.copy()

    # Tennis has no draws — fill missing Draw_Odds with a very large number
    # so the implied draw probability is ~0.
    df["Draw_Odds"] = df["Draw_Odds"].fillna(999.0)
    df["Home_Team_Odds"] = df["Home_Team_Odds"].fillna(df["Home_Team_Odds"].median())
    df["Away_Team_Odds"] = df["Away_Team_Odds"].fillna(df["Away_Team_Odds"].median())

    # Implied probabilities from decimal odds: p = 1 / odds
    df["imp_home"] = 1.0 / df["Home_Team_Odds"]
    df["imp_away"] = 1.0 / df["Away_Team_Odds"]
    df["imp_draw"] = 1.0 / df["Draw_Odds"]

    # Bookmaker margin (overround) — total implied probability above 1.0
    df["overround"] = df["imp_home"] + df["imp_away"] + df["imp_draw"]

    # Normalize implied probs so they sum to 1 (remove the margin)
    df["prob_home"] = df["imp_home"] / df["overround"]
    df["prob_away"] = df["imp_away"] / df["overround"]
    df["prob_draw"] = df["imp_draw"] / df["overround"]

    # Difference between favorite & underdog probabilities (measure of match imbalance)
    df["fav_gap"] = (df["prob_home"] - df["prob_away"]).abs()

    # One-hot encode sport
    for sport in SPORTS:
        df[f"sport_{sport}"] = (df["Sport"] == sport).astype(int)

    return df


def build_target(df: pd.DataFrame) -> pd.Series:
    """Encode outcome from team-name comparisons: 0=Home, 1=Away, 2=Draw."""
    actual_is_home = df["Actual_Winner"] == df["Home_Team"]
    actual_is_away = df["Actual_Winner"] == df["Away_Team"]
    y = np.where(actual_is_home, 0, np.where(actual_is_away, 1, 2))
    return pd.Series(y, index=df.index, name="outcome")


FEATURE_COLS = [
    "Home_Team_Odds", "Away_Team_Odds", "Draw_Odds",
    "imp_home", "imp_away", "imp_draw",
    "overround", "prob_home", "prob_away", "prob_draw",
    "fav_gap",
    *[f"sport_{s}" for s in SPORTS],
]


# --------------------------------- Training -----------------------------------
def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"  -> {len(df)} matches, sports: {df['Sport'].unique().tolist()}")

    df = build_features(df)
    y = build_target(df)
    X = df[FEATURE_COLS]

    # Baseline: how good is the provided Predicted_Winner column?
    baseline_acc = (df["Predicted_Winner"] == df["Actual_Winner"]).mean()
    print(f"\nBaseline (dataset's own Predicted_Winner): {baseline_acc:.3f} accuracy")

    # Baseline 2: always pick whichever side has the lowest odds (favorite)
    fav_pick = np.where(df["Home_Team_Odds"] <= df["Away_Team_Odds"], 0, 1)
    fav_acc = accuracy_score(y, fav_pick)
    print(f"Baseline (always pick favorite by odds):     {fav_acc:.3f} accuracy")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
        ),
    }

    print("\n" + "=" * 60)
    print("Model comparison (held-out 20% test set)")
    print("=" * 60)

    results = {}
    best_name, best_model, best_acc = None, None, -1.0
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        print(f"\n{name}: {acc:.3f}")
        print(classification_report(
            y_test, preds,
            labels=[0, 1, 2],
            target_names=["Home Win", "Away Win", "Draw"],
            zero_division=0,
        ))
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    print("\n" + "=" * 60)
    print(f"Best model: {best_name} ({best_acc:.3f} accuracy)")
    print("=" * 60)

    cm = confusion_matrix(y_test, best_model.predict(X_test), labels=[0, 1, 2])
    print("\nConfusion matrix (rows = actual, cols = predicted):")
    print("                  Home   Away   Draw")
    for i, label in enumerate(["Home Win", "Away Win", "Draw    "]):
        print(f"  Actual {label}  {cm[i, 0]:>4d}   {cm[i, 1]:>4d}   {cm[i, 2]:>4d}")

    # Persist artifacts
    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    metadata = {
        "best_model": best_name,
        "test_accuracy": float(best_acc),
        "baseline_dataset_prediction": float(baseline_acc),
        "baseline_favorite_pick": float(fav_acc),
        "all_results": {k: float(v) for k, v in results.items()},
        "feature_columns": FEATURE_COLS,
        "sports": SPORTS,
        "class_labels": {"0": "Home Win", "1": "Away Win", "2": "Draw"},
    }
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved model -> {MODEL_DIR/'model.pkl'}")
    print(f"Saved metadata -> {MODEL_DIR/'metadata.json'}")


if __name__ == "__main__":
    main()
