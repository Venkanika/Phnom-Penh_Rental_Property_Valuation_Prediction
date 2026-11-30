"""Phnom Penh Rent Estimator - Streamlit demo for the final ML project.

Run it from the project folder:
    pip install -r requirements.txt
    streamlit run app.py

The app re-trains the final models from the files in data/ the first time it starts
(about 10 seconds, then cached), so it always matches model_training_evaluation.ipynb.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
NUMBER_COLUMNS = ["Bathrooms", "Bedrooms", "Area_Sqm"]
LUXURY_PRICE = 2000

# Best settings found with GridSearchCV in model_training_evaluation.ipynb (sections 2 and 3)
POLY_ALPHA = 0.1
XGB_SETTINGS = dict(learning_rate=0.03, max_depth=5, n_estimators=200, subsample=0.8)

# Repeated grouped cross-validation results (notebook section 4.2, 20 splits of the training set)
CV_RESULTS = pd.DataFrame(
    {
        "Model": ["Mean baseline", "Linear Regression", "Polynomial Ridge", "XGBoost"],
        "R² (mean)": [-0.03, 0.55, 0.65, 0.72],
        "R² (spread ±)": [0.04, 0.19, 0.14, 0.07],
        "Average error (MAE)": ["$541", "$355", "$261", "$235"],
    }
)


# ---------------------------------------------------------------------------
# Model (same class as in model_training_evaluation.ipynb)
# ---------------------------------------------------------------------------
class LogPriceRegressor(BaseEstimator, RegressorMixin):
    """Fit `regressor` on log(1 + Price), predict in dollars with Duan's smearing correction.

    Log predictions are clipped to the training price range, so the model never extrapolates wildly.
    """

    def __init__(self, regressor, smearing=True):
        self.regressor = regressor
        self.smearing = smearing

    def fit(self, X, y):
        y_log = np.log1p(np.asarray(y, dtype=float))
        self.log_min_, self.log_max_ = y_log.min(), y_log.max()
        self.regressor_ = clone(self.regressor).fit(X, y_log)
        if self.smearing:
            out_of_fold = cross_val_predict(clone(self.regressor), X, y_log,
                                            cv=KFold(n_splits=5, shuffle=True, random_state=42))
            out_of_fold = np.clip(out_of_fold, self.log_min_, self.log_max_)
            self.smearing_factor_ = float(np.mean(np.exp(y_log - out_of_fold)))
        else:
            self.smearing_factor_ = 1.0
        return self

    def predict(self, X):
        log_pred = np.clip(self.regressor_.predict(X), self.log_min_, self.log_max_)
        return np.exp(log_pred) * self.smearing_factor_ - 1


def make_poly_model():
    numbers = Pipeline([
        ("scale_before", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scale_after", StandardScaler()),
    ])
    prep = ColumnTransformer([("numbers", numbers, NUMBER_COLUMNS)], remainder="passthrough")
    return LogPriceRegressor(Pipeline([("prep", prep), ("ridge", Ridge(alpha=POLY_ALPHA))]))


def make_xgb_model():
    return LogPriceRegressor(XGBRegressor(objective="reg:squarederror", random_state=42,
                                          n_jobs=1, **XGB_SETTINGS))


# ---------------------------------------------------------------------------
# Data and training (cached: runs once per server start)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    X_train = pd.read_csv(DATA / "X_train.csv")
    y_train = pd.read_csv(DATA / "y_train.csv")["Price"]
    groups = pd.read_csv(DATA / "groups_train.csv")["Group"]
    clean = pd.read_csv(DATA / "Property_Clean_Data.csv")
    return X_train, y_train, groups, clean


@st.cache_resource(show_spinner="Training the models (first start only, about 10 seconds)...")
def train_models():
    X_train, y_train, groups, _ = load_data()
    models = {
        "XGBoost": make_xgb_model().fit(X_train, y_train),
        "Polynomial Ridge": make_poly_model().fit(X_train, y_train),
        "Linear Regression": LinearRegression().fit(X_train, y_train),
    }
    # Typical range: how far were real rents from predictions made WITHOUT seeing them?
    # Out-of-fold predictions, twin listings kept in the same fold (same as the notebook).
    folds = list(GroupKFold(n_splits=5).split(X_train, y_train, groups))
    out_of_fold = cross_val_predict(make_xgb_model(), X_train, y_train, cv=folds)
    ratio = y_train.to_numpy() / out_of_fold
    low, high = np.quantile(ratio, [0.25, 0.75])
    return models, float(low), float(high)


def make_features(inputs, columns, scaler):
    """Turn the form inputs into one row with exactly the columns the models were trained on."""
    row = pd.DataFrame(0.0, index=[0], columns=columns)
    numbers = pd.DataFrame([[inputs["bathrooms"], inputs["bedrooms"], inputs["area"]]],
                           columns=NUMBER_COLUMNS)
    row[NUMBER_COLUMNS] = scaler.transform(numbers)
    # One-hot columns: the baseline group (7 Makara, Apartment) has no column of its own
    for column in (f"District_{inputs['district']}", f"Category_{inputs['category']}"):
        if column in row.columns:
            row[column] = 1
    furnishing = inputs["furnishing"]
    row["Furn_Level1"] = int(furnishing in ("Semi-Furnished", "Furnished"))
    row["Furn_Level2"] = int(furnishing == "Furnished")
    row["Furn_Unknown"] = int(furnishing == "Unknown")
    return row


def money(value):
    return f"${value:,.0f}"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Phnom Penh Rent Estimator", layout="wide")
st.markdown(
    """
    <style>
      .block-container {max-width: 1150px; padding-top: 2.2rem;}
      [data-testid="stMetricValue"] {font-size: 2.6rem; color: #0F766E;}
      .range-text {font-size: 1.05rem; color: #334155; margin-top: -0.4rem;}
      .note {color: #475569; font-size: 0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

X_train, y_train, groups_train, clean = load_data()
# scaler.pkl is this project's own file, written by data_cleaning_encoding.ipynb.
# (joblib/pickle can run code, so never load a .pkl file from an unknown source.)
scaler = joblib.load(DATA / "scaler.pkl")
models, range_low, range_high = train_models()

st.title("Phnom Penh Rent Estimator")
st.markdown(
    '<p class="note">Estimate the monthly rent of a property in Phnom Penh from its size, location and type. '
    f"Trained on {len(clean)} real listings · Machine Learning final project.</p>",
    unsafe_allow_html=True,
)

tab_estimate, tab_models, tab_data = st.tabs(["Estimate rent", "How good is the model?", "About the data"])

# --- Tab 1: estimate -------------------------------------------------------
with tab_estimate:
    col_input, col_result = st.columns([1, 1.25], gap="large")

    categories = sorted(clean["Category"].unique())
    districts = sorted(clean["District"].unique())
    furnishings = ["Furnished", "Semi-Furnished", "Unfurnished", "Unknown"]

    with col_input:
        with st.container(border=True):
            st.subheader("Property details")
            category = st.selectbox("Property type", categories, index=categories.index("Apartment"))
            district = st.selectbox("District", districts, index=districts.index("Boeng Keng Kang"))
            furnishing = st.selectbox("Furnishing", furnishings)
            c1, c2 = st.columns(2)
            bedrooms = c1.number_input("Bedrooms", min_value=1, max_value=16, value=1, step=1)
            bathrooms = c2.number_input("Bathrooms", min_value=1, max_value=12, value=1, step=1)
            area = st.number_input("Area (m²)", min_value=15, max_value=1000, value=50, step=5)

    inputs = dict(category=category, district=district, furnishing=furnishing,
                  bedrooms=bedrooms, bathrooms=bathrooms, area=area)
    features = make_features(inputs, X_train.columns, scaler)
    estimate = float(models["XGBoost"].predict(features)[0])

    with col_result:
        with st.container(border=True):
            st.metric("Estimated monthly rent", money(estimate))
            st.markdown(
                f'<p class="range-text">Typical range: <b>{money(estimate * range_low)} – '
                f"{money(estimate * range_high)}</b></p>"
                '<p class="note">In our tests, half of the real rents fell inside this range. '
                "Prediction by the XGBoost model.</p>",
                unsafe_allow_html=True,
            )

        # Honest reliability warnings
        if estimate > LUXURY_PRICE:
            st.warning("Luxury property: for rents above $2,000 the model's errors are often more than $1,000, "
                       "because the data has no land size, view, pool or building quality.")
        if (bedrooms > clean["Bedrooms"].max() or bathrooms > clean["Bathrooms"].max()
                or area > clean["Area_Sqm"].max()):
            st.warning("These numbers are outside the range of the training listings, "
                       "so the estimate is less reliable.")
        if area / bedrooms < 6:
            st.warning("Less than 6 m² per bedroom is not realistic; please check the inputs.")

        with st.expander("Compare the three models"):
            comparison = pd.DataFrame({
                "Model": list(models),
                "Estimate": [money(float(m.predict(features)[0])) for m in models.values()],
                "R² in tests": ["0.72", "0.65", "0.55"],
            })
            st.dataframe(comparison, hide_index=True, width="stretch")
            st.markdown('<p class="note">XGBoost is used for the main estimate because it was the most '
                        "accurate in cross-validation. A straight line (Linear Regression) can even "
                        "predict negative rents for small listings.</p>", unsafe_allow_html=True)

    st.subheader("Similar real listings")
    similar = clean[(clean["Category"] == category) & (clean["District"] == district)].copy()
    where = f"{category} listings in {district}"
    if similar.empty:
        similar = clean[clean["Category"] == category].copy()
        where = f"{category} listings in any district (none found in {district})"
    similar["distance"] = (similar["Bedrooms"] - bedrooms).abs() * 30 + (similar["Area_Sqm"] - area).abs()
    similar = similar.sort_values("distance").head(5)
    st.caption(f"Closest {len(similar)} {where}, from the cleaned dataset.")
    st.dataframe(
        similar[["Bedrooms", "Bathrooms", "Area_Sqm", "Furnishing", "District", "Price"]],
        hide_index=True,
        width="stretch",
        column_config={
            "Area_Sqm": st.column_config.NumberColumn("Area (m²)", format="%d"),
            "Price": st.column_config.NumberColumn("Rent / month", format="$%d"),
        },
    )

# --- Tab 2: model quality --------------------------------------------------
with tab_models:
    st.subheader("Model comparison")
    st.markdown(
        '<p class="note">Scores from repeated cross-validation: 20 different train/validation splits, '
        "with near-identical listings always kept on the same side, so the model is never tested on a "
        "copy of something it has seen.</p>",
        unsafe_allow_html=True,
    )
    st.dataframe(CV_RESULTS, hide_index=True, width="stretch")
    st.markdown(
        """
- **R²** – share of the differences in rent the model explains (1.0 = perfect, 0 = no better than guessing the average).
- **MAE** – average error in dollars. The median rent is about **$500**.
- XGBoost explains about **72%** of the variation and is wrong by about **$235** on average; for a typical
  (non-luxury) listing the error is about **$120**.
"""
    )

    st.subheader("Predictions on the test set")
    choice = st.segmented_control("Model", ["XGBoost", "Polynomial Ridge", "Linear Regression"],
                                  default="XGBoost")
    prefix = {"XGBoost": "xgb", "Polynomial Ridge": "poly", "Linear Regression": "linr"}[choice or "XGBoost"]
    f1, f2 = st.columns(2, gap="medium")
    f1.image(str(FIGURES / f"{prefix}_actual_vs_predicted.png"),
             caption="Actual vs predicted: points on the dashed line are perfect predictions.")
    f2.image(str(FIGURES / f"{prefix}_residual_plot.png"),
             caption="Residuals: actual minus predicted. Points far above zero are under-predicted.")

# --- Tab 3: data -----------------------------------------------------------
with tab_data:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Listings", len(clean))
    m2.metric("Districts", clean["District"].nunique())
    m3.metric("Property types", clean["Category"].nunique())
    m4.metric("Median rent", money(clean["Price"].median()))

    st.subheader("Median rent by property type")
    by_type = (clean.groupby("Category")["Price"].median().sort_values()
               .rename("Median rent ($)").reset_index())
    st.bar_chart(by_type, x="Category", y="Median rent ($)", color="#0F766E", horizontal=True, height=360)

    st.subheader("What we learned")
    st.markdown(
        """
- **Size and type matter most.** Bedrooms, area and property type (villa, house, shophouse vs apartment)
  drive the price.
- **Rent is not a straight line.** Models that learn on the log of the price (Polynomial Ridge, XGBoost)
  clearly beat Linear Regression.
- **Extra synthetic data did not help.** Noisy copies of listings add no new information.
"""
    )
    st.subheader("Limitations")
    st.markdown(
        """
- **District effects reflect what was listed, not true location value.** In this dataset Dangkao has the
  highest median rent because most of its listings are villas, while Daun Penh listings are mostly small
  apartments.
- **Luxury rentals are hard to predict.** The data has no floor, view, land size, pool or building age.
- **Small dataset:** about 600 listings with 6 features, collected online at one point in time.
"""
    )
