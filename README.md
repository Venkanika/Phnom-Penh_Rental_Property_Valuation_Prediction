# Phnom-Penh-Rental-Property-Valuation-Prediction

This is a final group project in Machine Learning course.
Team: Sok Venkanika, Lin Dalika, Phannsith Sakona, Kun Mouyteang.

## How to run

```bash
pip install -r requirements.txt
```

Run the notebooks in `src/` in this order (each one reads the files the previous one saved in `data/`):

1. `data_cleaning_encoding.ipynb` – removes duplicates and impossible listings, merges rare categories,
   encodes the features, makes a twin-aware train/test split and saves `data/X_*.csv`, `data/y_*.csv`,
   `data/groups_train.csv` and `data/scaler.pkl`.
2. `model_training_evaluation.ipynb` – trains and compares Linear Regression, Polynomial Ridge and XGBoost,
   saves the plots to `figures/`, and runs the data-augmentation experiment.

## Web demo

An interactive Streamlit app lets you enter a property (type, district, furnishing, rooms, area) and get an
estimated monthly rent with a typical range, plus similar real listings and the model comparison.

```bash
streamlit run app.py
```

The app trains the final models from the files in `data/` on its first start (about 10 seconds),
so run `data_cleaning_encoding.ipynb` first if `data/` is empty.

## Results (repeated grouped cross-validation, 20 splits)

| Model | Mean CV R² | Mean CV MAE |
|---|---|---|
| Mean baseline | -0.03 | $541 |
| Linear Regression | 0.55 ± 0.19 | $355 |
| Polynomial Ridge (log price) | 0.67 ± 0.09 | $253 |
| XGBoost (log price + smearing) | 0.72 ± 0.07 | $235 |
