# 🏠 House Price Prediction
### End-to-End Regression Pipeline + Streamlit App — Seattle Area, Washington

![Python](https://img.shields.io/badge/Python-3.13+-blue)
![Sklearn](https://img.shields.io/badge/Scikit--learn-1.9-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Status](https://img.shields.io/badge/Status-Complete-green)

--- 

**🌐 Try the app online:** https://house-prices-seattle.streamlit.app

**created with**: https://share.streamlit.io/ 

---

## 📋 Project Overview

A complete **end-to-end regression pipeline** that predicts house sale prices
in the Seattle area of Washington State, using real estate sales from
May to July 2014.

This project demonstrates production-ready data science practices: leakage-free
pipelines, deliberate feature engineering, multi-model comparison, a log-price
target, model explanation with SHAP, and honest evaluation on unseen data.

It also includes a **Streamlit web app**: enter a house's details in a form and
get its predicted price. See **🚀 Getting Started** below to run it on your computer.

---

## 🚀 Getting Started — Run the App

### What you need

- **Python 3.13 or newer** — download it from [python.org](https://www.python.org/downloads/).
  On Windows, tick **"Add Python to PATH"** during installation.
- **Git** — download it from [git-scm.com](https://git-scm.com/downloads)
  (or download the project as a ZIP from GitHub: **Code → Download ZIP**).

To check both are installed, open a terminal (on Windows: **PowerShell**) and run:

```bash
python --version
git --version
```

### Step 1 — Download the project

```bash
git clone https://github.com/MaykInvest/House_Prices_Prediction.git
cd House_Prices_Prediction
```

All the next commands must be run **inside this `House_Prices_Prediction` folder**.

### Step 2 — Create a virtual environment

A virtual environment keeps this project's libraries separate from the rest of your computer.

```bash
python -m venv .venv
```

Then activate it:

| System | Command |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (Command Prompt) | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

When it is active, your terminal line starts with **`(.venv)`**.

### Step 3 — Install the libraries

```bash
pip install -r requirements.txt
```

This installs everything the app and the notebook need, including Streamlit,
scikit-learn and LightGBM, in the exact versions the model was saved with.
It can take a few minutes the first time.

### Step 4 — Start the app

```bash
streamlit run app.py
```

Your browser opens the app at **http://localhost:8501**. If it doesn't open by
itself, copy that address into your browser.

> The first time, Streamlit may ask for your email in the terminal. It's optional:
> just press **Enter** to skip it.

### Step 5 — Use the app

1. Choose the **city**, then a **ZIP code** from that city.
2. Fill in the house's details: bedrooms, bathrooms, floors, above-ground area,
   basement, lot size, year built and year renovated (`0` if never renovated).
3. Set the **view** and **condition** sliders, and tick **Waterfront** if it applies.
4. Click **Predict price**.

The app calculates `house_age`, `was_renovated` and `years_since_update` exactly
like the notebook, then shows the predicted price.

> Prices are in **2014 dollars**, because the model was trained on 2014 sales.
> On unseen houses, the model is off by about **$91k (16%)** on average.

### Step 6 — Stop the app

Go back to the terminal and press **`Ctrl + C`**.

To start it again later, open a terminal in the project folder, activate the
virtual environment (Step 2, activation only) and run `streamlit run app.py`.

### Troubleshooting

| Problem | Solution |
|---|---|
| `streamlit` is not recognized | The virtual environment isn't active: repeat the activation in Step 2. Or run `python -m streamlit run app.py`. |
| PowerShell says running scripts is disabled when activating | Use the Command Prompt instead (`.venv\Scripts\activate.bat`), or skip activation and run `.venv\Scripts\python -m streamlit run app.py`. |
| `FileNotFoundError: house_price_model.pkl` or `locations.csv` | You're not in the project folder. `cd` into `House_Prices_Prediction` and run the command again. |
| Error while loading the model | The library versions differ from the ones the model was saved with. Run `pip install -r requirements.txt` again inside the virtual environment. |
| Port 8501 is already in use | Another app is running. Stop it, or run `streamlit run app.py --server.port 8502`. |

---

## 📓 Run the Notebook (optional)

To see or re-run the whole analysis, with the virtual environment active:

```bash
jupyter lab project.ipynb
```

The dataset is downloaded automatically by `kagglehub` when the notebook runs.
Running the notebook from top to bottom also re-creates `house_price_model.pkl`,
`locations.csv` and `House_Prices_Report.html`.

---

## 🎯 Objective

Predict the **sale price** of a house given its physical characteristics,
location, and condition — using only information available at the time of listing.

---

## 📦 Dataset

| Property | Detail |
|---|---|
| **Source** | [USA House Prices — Kaggle (`fratzcan/usa-house-prices`)](https://www.kaggle.com/datasets/fratzcan/usa-house-prices) |
| **Size** | 4,140 house sales, 18 columns |
| **Period** | May — July 2014 |
| **Location** | Seattle area, Washington, USA (43 cities, 77 ZIP codes) |
| **Target** | `price` (continuous, USD) |
| **Features** | Bedrooms, bathrooms, sqft, floors, waterfront, view, condition, year built, renovations, city, ZIP code |

---

## 🗺️ Pipeline

| Step | Description |
|---|---|
| 1 | Load the data with `kagglehub` and inspect its structure |
| 2 | Structural cleaning — duplicates, missing-value check |
| 3 | Remove data-entry errors with fixed per-row rules — $0 prices and impossible price per sq ft (below $50 or above $1,500) |
| 4 | Feature engineering — `house_age`, `was_renovated`, `years_since_update` |
| 5 | Exploratory Data Analysis — Sweetviz report on the cleaned dataset |
| 6 | Train/test split (80/20) |
| 7 | Preprocessing pipeline — imputation + scaling, one-hot `city`, target-encoded `statezip` |
| 8 | All models trained on **log(price)** with `TransformedTargetRegressor` |
| 9 | Baseline model — `DummyRegressor` |
| 10 | Model comparison — Ridge, Random Forest, XGBoost, LightGBM (5-fold CV) |
| 11 | Hyperparameter tuning — `GridSearchCV` on the winner, optimizing CV MAE |
| 12 | Final evaluation — MAE, RMSE, R², MAPE and error analysis on the test set |
| 13 | Export — full pipeline saved with `joblib`, plus `locations.csv` for the app |
| 14 | Model explanation — SHAP |
| 15 | Streamlit web app — `app.py` |

Steps 3 and 4 run before the split because each rule or feature uses only the
house's own values. Everything **learned from the data** (medians, scaling,
target encoding) happens inside the pipeline and is fitted on training data only.

---

## 🔧 Feature Engineering

Three new features derived from raw columns:

| Feature | Description |
|---|---|
| `house_age` | How old the house was when sold (`sale_year - yr_built`) |
| `was_renovated` | Binary flag — was the house ever renovated? |
| `years_since_update` | Years since last renovation or original build |

Raw columns (`yr_built`, `yr_renovated`, `date`) are dropped after derivation, along with
`street` (almost unique per house) and `country` (always "USA").

---

## 🤖 Models Compared

5-fold cross-validation on the training set (3,268 houses):

| Model | CV MAE | CV RMSE | CV R² |
|---|---|---|---|
| **LightGBM 🏆 Winner** | **$92,761** | **$180,091** | **0.750** |
| Ridge | $95,217 | $190,493 | 0.721 |
| Random Forest | $96,061 | $181,349 | 0.746 |
| XGBoost | $97,085 | $192,917 | 0.713 |
| Baseline (DummyRegressor) | $228,721 | $367,641 | -0.048 |

**LightGBM won** with a CV MAE 59% lower than the baseline. All four models are
within about $4,300 of each other; Ridge coming second shows that most of the
price is explained by size, condition and location.

---

## 🔧 Hyperparameter Tuning

| Tool | Parameters tuned | Best parameters | Result |
|---|---|---|---|
| `GridSearchCV` (5-fold, CV MAE) | `n_estimators`, `learning_rate`, `num_leaves` | `n_estimators=600`, `learning_rate=0.1`, `num_leaves=3` | CV MAE $90,215 · CV RMSE $171,130 |

---

## 📊 Final Evaluation

Evaluated once on **817 unseen test houses**:

| Metric | Test Set |
|---|---|
| **MAE** | $90,523 |
| **RMSE** | $197,220 |
| **R²** | 0.762 |
| **MAPE** | 16.2% |

- 74% of predictions are within 20% of the real price, 44% within 10%.
- The test RMSE is 15.2% above the CV RMSE, but almost all of that gap comes from
  **one $7.06M house** predicted at $3.30M. Without it, the test RMSE is $147,097,
  below the CV RMSE.

---

## 🧠 Model Explanation (SHAP)

Typical size of each feature's effect on the predicted price:

| Feature | Typical effect |
|---|---|
| `statezip` (ZIP code) | ~29% |
| `sqft_living` | ~20% |
| `city` | ~9% |
| `sqft_above` | ~4% |
| `view` | ~3% |

**Location and size drive the price.** Age, renovation history and the number of
bedrooms matter much less.

---

## ⚠️ Key Findings & Limitations

**1. LightGBM beat all models, but narrowly**
All four models cut the baseline error by more than half and are close to each other.

**2. Very expensive homes are underestimated**
The model recognizes what makes a luxury house special (size, ZIP code, waterfront),
but the training data contains very few of them, so it can't learn how high such
prices go. Cheap houses, in contrast, tend to be predicted too high.

**3. Small dataset**
About 3,300 training houses, covering only three months of 2014.

**4. Feature engineering is outside the saved pipeline**
New houses must have `house_age`, `was_renovated` and `years_since_update`
calculated before calling `.predict()`. The Streamlit app does this for you;
in your own code, see **Use the Model in Python** below.

---

## 🔮 Use the Model in Python

Without the app, you can load the saved pipeline and predict directly:

```python
import joblib
import pandas as pd

# Load the exported pipeline
model = joblib.load('house_price_model.pkl')

# Predict on a new house (the three engineered features must be calculated first)
new_house = pd.DataFrame([{
    'bedrooms'        : 3,
    'bathrooms'       : 2.0,
    'sqft_living'     : 1800,
    'sqft_lot'        : 5000,
    'floors'          : 1.0,
    'waterfront'      : 0,
    'view'            : 0,
    'condition'       : 3,
    'sqft_above'      : 1800,
    'sqft_basement'   : 0,
    'city'            : 'Seattle',
    'statezip'        : 'WA 98101',
    'house_age'       : 25,
    'was_renovated'   : 0,
    'years_since_update': 25,
}])

predicted_price = model.predict(new_house)[0]
print(f"Predicted price: ${predicted_price:,.0f}")
```

> Keep the columns in this order: it is the order the model was trained with.

---

## 🛠️ Tech Stack

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.13+ | Core language |
| Pandas | 3.1 | Data manipulation |
| Scikit-learn | 1.9 | Modeling & pipelines |
| XGBoost | 3.4 | Gradient boosting |
| LightGBM | 4.7 | Gradient boosting |
| SHAP | 0.54 | Model explanation |
| Sweetviz | 2.3 | EDA report |
| Matplotlib/Seaborn | — | Visualization |
| Joblib | — | Model export |
| Streamlit | 1.66 | Web app |

---

## 📁 Project Structure

```
House_Prices_Prediction/
│
├── app.py                     # Streamlit web app
├── project.ipynb              # Main notebook — full pipeline
├── house_price_model.pkl      # Exported pipeline (preprocessing + tuned LightGBM), used by the app
├── locations.csv              # Valid city / ZIP code pairs for the app's dropdowns
├── House_Prices_Report.html   # Sweetviz EDA report (cleaned dataset)
├── requirements.txt           # Libraries and versions
├── LICENSE
└── README.md
```

---

## 🚀 Next Steps

- Publish the app on Streamlit Community Cloud so it has a public link
- Show a SHAP chart in the app explaining each prediction
- Move the feature engineering into the pipeline so the model takes raw columns
- Add geospatial features — distance to city center, school district ratings
- Collect more data, especially for expensive homes
- Add a FastAPI endpoint for other programs to request predictions

---

## 📝 Changelog

**Latest update**
- 📝 README: new **Getting Started** guide to install and run the app step by step (Windows, macOS and Linux), with troubleshooting

**Previous update**
- ✨ **Added a Streamlit web app** (`app.py`) to predict a house's price from a form
- ✨ Added `locations.csv` (valid city / ZIP code pairs), exported by the notebook for the app
- 🔧 Hyperparameter tuning now optimizes **CV MAE**, the same metric used to choose the winning model
- 🔧 The test RMSE without the most expensive house is now calculated in the notebook instead of written by hand
- 🔧 SHAP: the one-hot city effects are added up with their signs before measuring their size
- 📝 Notebook text fixed to match the code (when the cleaning runs, old tuning numbers, typos)
- 📝 Notebook re-run from top to bottom in a fresh kernel
- 📝 README rewritten to match the current project

---

## 👤 Author

**Maykon Jonattan**
---

*This project was built as part of a data science portfolio demonstrating
end-to-end regression modeling with production-ready practices.*
