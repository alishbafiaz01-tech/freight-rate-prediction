# Freight Rate Prediction Challenge — Solution

Predicts `posted_rate` for freight loads. Final model: gradient-boosted trees (scikit-learn `HistGradientBoostingRegressor`)
on log(rate per mile), trained on cleaned development data, validated with forward-in-time splits.

## Run instructions

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

# data files go in data/: train_test.csv, validation.csv,
# validation_predictions_template.csv, december_chart_inputs.csv
python run.py                      # validation + final fit + predictions (~1 min)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`run.py` writes:

| File | Content |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for all 12,000 loads |
| `data/december_chart_inputs.csv` | same file as provided, `predicted_rate` filled |
| `reports/cv_metrics.csv` | forward-chaining validation metrics |
| `scorer_results/candidate_december.png` | chart produced by `score.py` |

## Files

- `features.py` – cleaning + feature engineering
- `run.py` – time-based validation, final training, predictions, December inputs
- `score.py` – provided scorer (unchanged)

## Approach (short)

- **Split:** validation.csv is Nov–Dec 2025 and train_test.csv is Jan–Oct 2025, so a random split would leak the future.
  I use forward-chaining folds (train Jan–Apr→May–Jun, Jan–Jun→Jul–Aug, Jan–Aug→Sep–Oct); the last fold mimics the real task.
- **Data quality:** negative weights (sign errors) → absolute value; missing weight/market_index flagged and imputed
  (market_index by that day's median); 652 rows (1.4%) with implausible $/mile labels excluded from training only (never from scoring folds).
- **Features:** distance, equipment, weight, market_index, quote_signal, coordinates + geometry. City names are not used
  because validation has 8 cities unseen in training. Calendar features were dropped (they hurt on forward splits).
- **Target:** log(rate / distance); prediction = exp(·) × distance.
- **December chart:** market_index / quote_signal are not in the chart file, so they are taken from the per-date median of
  validation.csv features (7-day smoothed); city coordinates come from the data. No labels are used.
