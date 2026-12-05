# Stage 3 - Web App (Streamlit)
# Project: Machine Learning Prediction of CO2 Conversion in Ru-Catalysed CO2 Methanation
#          (Sabatier Reaction) in a Fixed-Bed Reactor
# Dataset: Mendeley Data 8snvr84df4 (DOI 10.17632/8snvr84df4), file ru_curated_v4.csv
# Course : Machine Learning in Chemical Engineering (CLO-3)
#
# Run locally :  streamlit run app.py
# Hosted      :  Streamlit Community Cloud (needs app.py, ru_curated_v4.csv, requirements.txt)

# Importing the libraries
import os

# --- crash prevention (same line as sir's files): must come BEFORE numpy ---
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")      # a web server has no screen: TkAgg (sir's pop-up backend) would crash here
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")      # keeps the page clean, no warning crashes

st.set_page_config(page_title="Ru-CO2 Methanation ML", page_icon="\u2697\ufe0f", layout="wide")

SEED = 42
try:
    BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE = os.getcwd()

TARGET = "CO2_conversion"
NUM_COLS = ["Ru_loading_wt", "SBET", "Reduction_Temperature", "Reduction_Time", "GHSV",
            "Pressure", "H2_CO2_ratio", "Reaction_Temperature", "Ru_BET_ratio", "T_P_proxy"]
CAT_COLS = ["Preparation_Method", "Support_Type", "Promoter_Type"]

# Final model settings found by GridSearchCV in Stage 2 (Random Forest, grouped CV)
RF_SETTINGS = dict(n_estimators=200, max_depth=6, max_features=0.5, min_samples_leaf=1,
                   random_state=SEED, n_jobs=1)

# Nested grouped cross-validation results from Stage 2 (all 37 papers, tuned inside each fold)
NESTED_CV = pd.DataFrame({
    "Model": ["Mean predictor (reference)", "MLR (baseline)", "KNN", "SVR", "Decision Tree",
              "Random Forest (final)"],
    "R2": [0.00, 0.07, 0.27, 0.40, 0.44, 0.53],
    "RMSE (% points)": [29.8, 28.8, 25.6, 23.1, 22.3, 20.5],
    "MAE (% points)": [26.1, 23.1, 21.0, 18.7, 17.0, 16.1],
})


# =====================================================================
# Data + model (same cleaning and preprocessing as Stage 2)
# =====================================================================
@st.cache_data(show_spinner=False)
def load_data():
     df = pd.read_csv(os.path.join(BASE, "C:\Users\LENOVO\Downloads\jobinggggggg\ru_curated_v4.csv")
    df = df[df["Exact_duplicate_of"].isna()].drop_duplicates()
    invalid = ((df[TARGET] < 0) | (df[TARGET] > 100) |
               (df["CH4_selectivity"] < 0) | (df["CH4_selectivity"] > 100) |
               (df["Reaction_Temperature"] < 100) | (df["Reaction_Temperature"] > 700) |
               (df["Pressure"] <= 0) | (df["Pressure"] > 10))
    df = df[~invalid].reset_index(drop=True)
    df["Promoter_Type"] = df["Promoter_Type"].replace({"Li\u207a": "Li"})
    return df


def build_preprocessor():
    num_plain = [c for c in NUM_COLS if c != "GHSV"]
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_plain),
        ("ghsv", Pipeline([("imputer", SimpleImputer(strategy="median")),
                           ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                           ("scaler", StandardScaler())]), ["GHSV"]),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=10, sparse_output=False))]), CAT_COLS),
    ])


def make(model):
    return Pipeline([("preprocessor", build_preprocessor()), ("model", clone(model))])


def metrics(y_true, y_pred):
    return {"R2": r2_score(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": mean_absolute_error(y_true, y_pred)}


@st.cache_resource(show_spinner="Training the model (first start only, about 10-20 s)...")
def train_everything():
    df = load_data()
    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET].values
    groups = df["DOI"].values
    # same grouped 80/20 split as Stage 2: test papers are never seen in training
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    baseline = make(LinearRegression()).fit(X.iloc[tr], y[tr])
    rf_train = make(RandomForestRegressor(**RF_SETTINGS)).fit(X.iloc[tr], y[tr])
    final = make(RandomForestRegressor(**RF_SETTINGS)).fit(X, y)      # used for live predictions
    y_test = y[te]
    pred_base = baseline.predict(X.iloc[te])
    pred_rf = rf_train.predict(X.iloc[te])
    pi = permutation_importance(rf_train, X.iloc[te], y_test, n_repeats=10, random_state=SEED,
                                scoring="neg_root_mean_squared_error", n_jobs=1)
    imp = pd.DataFrame({"Feature": X.columns, "RMSE increase": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("RMSE increase", ascending=False)
    return {"final": final, "y_test": y_test, "pred_base": pred_base, "pred_rf": pred_rf,
            "m_base": metrics(y_test, pred_base), "m_rf": metrics(y_test, pred_rf),
            "importance": imp, "n_test_rows": len(te), "n_test_papers": len(set(groups[te])),
            "n_train_rows": len(tr)}


def predict_one(model, row):
    """Prediction (%) + range between the 200 trees of the forest."""
    X_row = pd.DataFrame([row])[NUM_COLS + CAT_COLS]
    mean = float(model.predict(X_row)[0])
    Z = model.named_steps["preprocessor"].transform(X_row)
    per_tree = np.array([t.predict(Z)[0] for t in model.named_steps["model"].estimators_])
    return mean, float(np.percentile(per_tree, 10)), float(np.percentile(per_tree, 90))


def with_derived(row):
    row = dict(row)
    row["T_P_proxy"] = row["Reaction_Temperature"] * row["Pressure"]
    row["Ru_BET_ratio"] = row["Ru_loading_wt"] / row["SBET"]
    return row


data = load_data()
bundle = train_everything()
model = bundle["final"]


# =====================================================================
# Header
# =====================================================================
st.title("\u2697\ufe0f Ru-Catalysed CO\u2082 Methanation: ML Conversion Predictor")
st.caption("Machine Learning in Chemical Engineering | CLO-3 End-to-End Project | "
           "Group: [Name 1, Reg. No.] and [Name 2, Reg. No.]")

# =====================================================================
# 1. Introduction & Features
# =====================================================================
st.header("1. Introduction & Features")
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(
        """
**The chemical engineering problem.** The Sabatier reaction converts CO\u2082 and H\u2082 into methane
(CO\u2082 + 4H\u2082 \u2192 CH\u2084 + 2H\u2082O, \u0394H \u2248 \u2212165 kJ/mol) and is a route to recycle CO\u2082 into fuel.
Ru catalysts are very active, but conversion depends strongly on temperature, space velocity,
pressure and on the catalyst itself (support, promoter, Ru loading, surface area, preparation).
Testing every combination in the lab is slow and costly.

**What this tool does.** A Random Forest regression model, trained on literature data from
37 papers, predicts the **CO\u2082 conversion (%)** of a Ru catalyst in a fixed-bed reactor from the
operating conditions and catalyst properties you enter, so promising conditions can be screened
before experiments.

**Why ML instead of a mechanistic model.** Kinetic parameters change with every catalyst, support and
promoter, and the data come from many labs. A mechanistic model would need to be refitted for each
catalyst, while ML learns the non-linear interactions directly from data.
"""
    )
    st.markdown(
        f"""
**Key capabilities**
- Live prediction of CO\u2082 conversion from 11 inputs (units shown)
- Sensitivity trend for any input (temperature, GHSV, pressure, Ru loading ...)
- Model diagnostics: parity plot, residuals, feature importance, model comparison
- Honest limits: warnings when your inputs are outside well-covered data

**Data:** {len(data)} experiments from {data['DOI'].nunique()} papers (Mendeley Data, DOI 10.17632/8snvr84df4).
"""
    )
with c2:
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    box = dict(boxstyle="round,pad=0.5", fc="#eef3f8", ec="#2a5d8f")
    ax.text(5, 9.0, "SYSTEM BOUNDARY", ha="center", fontsize=9, color="#2a5d8f", weight="bold")
    ax.text(5, 7.2, "INPUTS\nT, P, GHSV, H\u2082/CO\u2082 ratio\nRu loading, S$_{BET}$, support,\npromoter, preparation,\nreduction T and time",
            ha="center", va="center", fontsize=8, bbox=box)
    ax.annotate("", xy=(5, 4.9), xytext=(5, 5.8), arrowprops=dict(arrowstyle="->", lw=1.8))
    ax.text(5, 4.0, "FIXED-BED REACTOR\nRu catalyst\nCO\u2082 + 4H\u2082 \u2192 CH\u2084 + 2H\u2082O",
            ha="center", va="center", fontsize=8, bbox=dict(boxstyle="round,pad=0.5", fc="#fdf1e3", ec="#c0752b"))
    ax.annotate("", xy=(5, 1.9), xytext=(5, 2.8), arrowprops=dict(arrowstyle="->", lw=1.8))
    ax.text(5, 1.0, "OUTPUT (ML model)\nCO\u2082 conversion (%)", ha="center", va="center", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.5", fc="#e8f4ea", ec="#3a8a4a"))
    st.pyplot(fig)
    plt.close(fig)

# =====================================================================
# 2. Interactive User Inputs (sidebar)
# =====================================================================
st.sidebar.header("2. Process inputs")
st.sidebar.caption("Change the values, the prediction updates instantly.")


def cats(col):
    vc = data[col].value_counts()
    return list(vc[vc >= 10].index)


st.sidebar.subheader("Reaction conditions")
T = st.sidebar.slider("Reaction temperature (\u00b0C)", 100, 600, 300, 5)
P = st.sidebar.slider("Pressure (MPa)", 0.1, 4.0, 0.1, 0.1)
ghsv = st.sidebar.number_input("GHSV (as in dataset: mL g\u207b\u00b9 h\u207b\u00b9 or h\u207b\u00b9)",
                               min_value=0.33, max_value=56000.0, value=60.0, step=10.0)
h2co2 = st.sidebar.slider("H\u2082/CO\u2082 molar ratio (-)", 3.0, 5.0, 4.0, 0.1)

st.sidebar.subheader("Catalyst properties")
ru = st.sidebar.slider("Ru loading (wt%)", 0.0, 28.0, 2.0, 0.1)
sbet = st.sidebar.slider("BET surface area (m\u00b2/g)", 5, 220, 68, 1)
red_T = st.sidebar.slider("Reduction temperature (\u00b0C)", 200, 723, 400, 10)
red_t = st.sidebar.slider("Reduction time (h)", 0.5, 4.0, 1.0, 0.5)
support = st.sidebar.selectbox("Support", cats("Support_Type"), index=0)
promoter = st.sidebar.selectbox("Promoter", cats("Promoter_Type"), index=0)
prep = st.sidebar.selectbox("Preparation method", cats("Preparation_Method"), index=0)

user_row = with_derived({
    "Ru_loading_wt": ru, "SBET": float(sbet), "Reduction_Temperature": float(red_T),
    "Reduction_Time": red_t, "GHSV": ghsv, "Pressure": P, "H2_CO2_ratio": h2co2,
    "Reaction_Temperature": float(T), "Preparation_Method": prep,
    "Support_Type": support, "Promoter_Type": promoter})

# =====================================================================
# 3. Live Model Prediction
# =====================================================================
st.header("3. Live Prediction")
pred, lo, hi = predict_one(model, user_row)
pred_c = float(np.clip(pred, 0, 100))

p1, p2, p3 = st.columns(3)
p1.metric("Predicted CO\u2082 conversion", f"{pred_c:.1f} %")
p2.metric("Spread between the 200 trees (10-90%)", f"{lo:.0f} - {hi:.0f} %")
p3.metric("Typical error on unseen catalysts", "\u00b1 20 % points")
st.progress(int(round(pred_c)))
st.caption("The 'typical error' is the RMSE of the final model in nested cross-validation on unseen "
           "papers (Stage 2). The tree spread is only a rough indication, not a confidence interval.")

warn = []
n_hp = int((data["Pressure"] > 0.1).sum())
if P > 0.1:
    warn.append(f"Only {n_hp} of {len(data)} experiments are above 0.1 MPa, so the model cannot "
                "reliably capture pressure effects. Treat the pressure dependence with caution.")
if T > 450:
    n_hT = int((data["Reaction_Temperature"] > 450).sum())
    warn.append(f"Only {n_hT} experiments are above 450 \u00b0C: predictions there are less reliable.")
if ghsv > 20000 or ghsv < 1:
    warn.append("GHSV is at the extreme end of the data (papers use different units), so the "
                "prediction is uncertain.")
n_cat = int(((data["Support_Type"] == support) & (data["Promoter_Type"] == promoter)).sum())
if n_cat < 10:
    warn.append(f"Only {n_cat} experiments combine this support with this promoter.")
for w in warn:
    st.warning(w)

with st.expander("Inputs sent to the model (including the two derived ones)"):
    show = pd.DataFrame({"Input": list(user_row.keys()), "Value": [str(v) for v in user_row.values()]})
    st.table(show)
    st.caption("Derived: T\u00d7P proxy = T \u00d7 P and Ru/BET ratio = Ru loading / S_BET (as in the dataset).")

# =====================================================================
# 4. Engineering Analysis & Interpretation
# =====================================================================
st.header("4. Engineering Analysis & Interpretation")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Sensitivity trend", "Parity & residuals",
                                        "Feature importance", "Model comparison",
                                        "Interpretation & limits"])

# ---- Tab 1: sensitivity ------------------------------------------------
with tab1:
    sweeps = {
        "Reaction temperature (\u00b0C)": ("Reaction_Temperature", np.arange(100, 601, 10)),
        "GHSV": ("GHSV", np.geomspace(1, 56000, 60)),
        "Ru loading (wt%)": ("Ru_loading_wt", np.arange(0.5, 28.1, 0.5)),
        "Pressure (MPa)": ("Pressure", np.arange(0.1, 4.01, 0.1)),
        "H\u2082/CO\u2082 ratio (-)": ("H2_CO2_ratio", np.arange(3.0, 5.01, 0.1)),
        "Reduction temperature (\u00b0C)": ("Reduction_Temperature", np.arange(200, 724, 10)),
    }
    choice = st.selectbox("Vary this input (all others stay as set in the sidebar)", list(sweeps.keys()))
    col, grid = sweeps[choice]
    rows = []
    for v in grid:
        r = dict(user_row)
        r[col] = float(v)
        rows.append(with_derived(r))
    sweep_df = pd.DataFrame(rows)[NUM_COLS + CAT_COLS]
    curve = np.clip(model.predict(sweep_df), 0, 100)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    if col == "Reaction_Temperature":
        sub = data[(data["Support_Type"] == support) & (data["Pressure"] <= 0.1)]
        ax.scatter(sub["Reaction_Temperature"], sub[TARGET], color="red", s=12, alpha=0.45,
                   label=f"Experiments: {support}, 0.1 MPa")
    ax.plot(grid, curve, color="blue", lw=2, label="Model prediction")
    ax.scatter([user_row[col]], [pred_c], color="black", zorder=5, label="Your current inputs")
    if col == "GHSV":
        ax.set_xscale("log")
    ax.set_xlabel(choice)
    ax.set_ylabel("CO\u2082 conversion (%)")
    ax.set_ylim(-3, 103)
    ax.set_title(f"Sensitivity trend: conversion vs {choice}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)
    if col == "Reaction_Temperature":
        st.markdown(
            "**Reading the curve.** Conversion is close to zero at low temperature because the reaction "
            "rate is kinetically limited (Arrhenius: rate rises exponentially with T). It rises steeply "
            "between roughly 250 and 400 \u00b0C and then levels off. Methanation is exothermic, so at "
            "higher T the thermodynamic equilibrium limit (Le Chatelier) caps the conversion. The "
            "data above 500 \u00b0C is sparse, so any decline there (expected from theory) is shown only "
            "weakly by this model.")
    elif col == "GHSV":
        st.markdown("**Reading the curve.** GHSV is the inverse of contact time, so higher GHSV should give "
                    "lower conversion. The dataset mixes GHSV units across papers, so the learned trend is "
                    "weak; do not over-interpret it.")
    elif col == "Pressure":
        st.markdown("**Reading the curve.** The reaction reduces the number of moles (5 \u2192 3), so "
                    "theory says higher pressure raises equilibrium conversion. Almost all data are at "
                    "0.1 MPa, so the model has little information here and this curve is **not reliable**.")

# ---- Tab 2: parity + residuals ------------------------------------------
with tab2:
    y_test, pb, pr = bundle["y_test"], bundle["pred_base"], bundle["pred_rf"]
    st.write(f"Test set: {bundle['n_test_rows']} experiments from {bundle['n_test_papers']} papers "
             f"that the model never saw during training (split by paper).")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    for a, p, t, m in [(axes[0], pb, "Baseline: Multiple Linear Regression", bundle["m_base"]),
                       (axes[1], pr, "Final: Random Forest", bundle["m_rf"])]:
        a.scatter(y_test, p, color="red", s=22, alpha=0.7)
        a.plot([0, 100], [0, 100], color="blue")
        a.set_title(f"{t}\nR\u00b2 = {m['R2']:.2f}, RMSE = {m['RMSE']:.1f}", fontsize=9)
        a.set_xlabel("Experimental CO\u2082 conversion (%)")
        a.grid(alpha=0.25)
    axes[0].set_ylabel("Predicted CO\u2082 conversion (%)")
    st.pyplot(fig)
    plt.close(fig)

    res = y_test - pr
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].scatter(pr, res, color="red", s=20, alpha=0.7)
    axes[0].axhline(0, color="blue")
    axes[0].set_xlabel("Predicted conversion (%)")
    axes[0].set_ylabel("Residual (% points)")
    axes[0].set_title("Residuals vs prediction")
    axes[0].grid(alpha=0.25)
    axes[1].hist(res, bins=20, color="blue", edgecolor="white")
    axes[1].set_xlabel("Residual (% points)")
    axes[1].set_title("Residual distribution")
    st.pyplot(fig)
    plt.close(fig)
    st.markdown(
        f"**Meaning.** On unseen papers the Random Forest has RMSE = {bundle['m_rf']['RMSE']:.1f} and "
        f"MAE = {bundle['m_rf']['MAE']:.1f} percentage points of CO\u2082 conversion. The straight-line "
        f"baseline has RMSE = {bundle['m_base']['RMSE']:.1f} and predicts impossible values "
        f"(below 0 % and above 100 %), because conversion is S-shaped in temperature and levels off. "
        "Residuals are scattered widely: catalysts and lab methods differ between papers, which the "
        "inputs cannot fully describe.")
    st.info("This test set has only 8 papers, so its numbers vary a lot. The more reliable result is the "
            "nested cross-validation over all 37 papers shown in the 'Model comparison' tab.")

# ---- Tab 3: importance ----------------------------------------------------
with tab3:
    imp = bundle["importance"].sort_values("RMSE increase")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(imp["Feature"], imp["RMSE increase"], xerr=imp["std"], color="blue")
    ax.set_xlabel("Increase in RMSE when the feature is shuffled (% points)")
    ax.set_title("Permutation importance (test set, unseen papers)")
    ax.grid(alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)
    top = bundle["importance"].iloc[0]
    st.markdown(
        f"**Meaning.** **{top['Feature']}** is the most important input (shuffling it raises RMSE "
        f"by {top['RMSE increase']:.1f} % points). The T\u00d7P proxy ranks second only because it is "
        "calculated from temperature. This matches reaction engineering: temperature sets "
        "both the rate (Arrhenius) and the equilibrium limit. Inputs with importance near zero or "
        "below zero add no reliable information on unseen papers. This does **not** prove they are "
        "unimportant physically; the data may not vary enough (for example pressure is almost "
        "always 0.1 MPa).")

# ---- Tab 4: comparison -----------------------------------------------------
with tab4:
    st.markdown("**Nested grouped cross-validation (all 37 papers, hyper-parameters tuned inside each "
                "fold with GridSearchCV).** Results from the Stage 2 script.")
    st.dataframe(NESTED_CV, hide_index=True)
    st.markdown(
        "- The mean predictor (always guess the average) has R\u00b2 \u2248 0, the reference for 'no skill'.\n"
        "- Multiple linear regression barely beats it, so the temperature and catalyst effects are "
        "strongly non-linear.\n"
        "- Random Forest is best (RMSE 20.5 % points), so it was chosen as the final model.\n"
        "- Tuning added only a small gain; most of the improvement comes from using a non-linear model.")

# ---- Tab 5: interpretation -------------------------------------------------
with tab5:
    st.markdown(
        """
**Chemical engineering reading of the model**

| Input | Textbook expectation | What this model shows |
|---|---|---|
| Temperature | Rate rises with T (Arrhenius) until the exothermic equilibrium limit caps conversion | Strongest effect; steep rise 250-400 \u00b0C, then a plateau |
| Pressure | Higher P favours methane (5 mol \u2192 3 mol, Le Chatelier) | Not learned: 96% of data are at 0.1 MPa |
| GHSV | Higher GHSV = shorter contact time = lower conversion | Weak and noisy (mixed units across papers) |
| Ru loading, BET area | More and better-dispersed metal sites raise activity | Small effect on unseen papers |
| Support, promoter, preparation | Metal-support interaction and basic sites change activity | Smaller effect than temperature |

**Limitations (be honest about these)**
- Data are compiled from 37 papers; the dataset itself notes that extraction was not fully verified.
- Conversion above the thermodynamic equilibrium appears in about 3% of rows, which is physically suspicious.
- Typical error on a new catalyst is about 16-20 percentage points, so use the tool for **screening trends, not for design**.
- No pressure or high-temperature extrapolation: the data do not cover it well.
"""
    )

st.divider()
st.caption("Data: Ru-catalysed CO\u2082 methanation database, Mendeley Data, DOI 10.17632/8snvr84df4. "
           "Model: Random Forest (scikit-learn), tuned with GridSearchCV in Stage 2. "
           "Educational tool for screening; not for plant design.")
