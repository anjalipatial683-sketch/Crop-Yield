from pathlib import Path
import re
import warnings
from io import StringIO
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# Page setup
# ------------------------------------------------------------
st.set_page_config(
    page_title="CropYield | Smart Agriculture",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A polished forest-green / warm-sand visual theme (no purple or pink).
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
        --ink: #172b25;
        --muted: #718078;
        --green: #1f6b50;
        --green2: #2e8b68;
        --mint: #e7f2eb;
        --cream: #f6f5ef;
        --gold: #d6a64b;
        --line: #e5e9e3;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f6f7f3; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(246,247,243,0.92); }
    [data-testid="stSidebar"] { background: #142c24; }
    [data-testid="stSidebar"] * { color: #eef5ef !important; }
    [data-testid="stSidebar"] .stRadio label { padding: 7px 0; }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1440px; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: #172b25; letter-spacing: -0.035em; }
    h1 { font-weight: 800 !important; }
    h2 { font-weight: 750 !important; }
    h3 { font-weight: 700 !important; }
    p, label, span { letter-spacing: -0.01em; }
    .hero {
        background: linear-gradient(115deg, #153d30 0%, #1f6b50 62%, #397f60 100%);
        padding: 34px 38px; border-radius: 22px; color: white;
        box-shadow: 0 14px 35px rgba(20,60,45,.13); margin-bottom: 22px;
        position: relative; overflow: hidden;
    }
    .hero:after {
        content: "🌾"; position: absolute; right: 5%; top: -26px;
        font-size: 130px; opacity: .13; transform: rotate(-13deg);
    }
    .hero h1 { color: white !important; font-size: 2.45rem; margin: 4px 0 8px 0; }
    .hero p { color: #dcece2; font-size: 1.02rem; max-width: 700px; margin: 0; }
    .eyebrow { text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 700; color: #c5dfce; }
    /* KPI cards: strong, visible card boundary and all text kept inside */
    .metric-card {
        display: flex !important; flex-direction: column !important;
        align-items: flex-start !important; justify-content: flex-start !important;
        box-sizing: border-box !important; width: 100% !important;
        min-height: 154px !important; height: 100% !important;
        background: #ffffff !important;
        border: 2px solid #b8cdbd !important;
        border-top: 6px solid #1f6b50 !important;
        border-radius: 16px !important; padding: 19px 17px !important;
        box-shadow: 0 7px 19px rgba(25,55,40,.10) !important;
        overflow: hidden !important; gap: 0 !important;
    }
    .metric-card .metric-label {
        display: block !important; width: 100% !important;
        min-height: 2.5em; margin: 0 0 9px 0 !important;
        color: #52665a !important; font-size: .72rem !important;
        line-height: 1.35 !important; font-weight: 800 !important;
        text-transform: uppercase; letter-spacing: .065em;
        overflow-wrap: anywhere;
    }
    .metric-card .metric-value {
        display: block !important; width: 100% !important;
        color: #18382c !important; font-family: 'Manrope', sans-serif !important;
        font-size: 1.95rem !important; font-weight: 800 !important;
        margin: 0 !important; line-height: 1.15 !important;
    }
    .metric-card .metric-note {
        display: block !important; width: 100% !important;
        color: #718078 !important; font-size: .76rem !important;
        line-height: 1.35 !important; margin-top: 8px !important;
    }
    @media (max-width: 900px) {
        .metric-card { min-height: 140px !important; padding: 16px 14px !important; }
        .metric-card .metric-label { font-size: .68rem !important; }
        .metric-card .metric-value { font-size: 1.7rem !important; }
    }
    .section-kicker { color: #2e8b68; text-transform: uppercase; letter-spacing: .14em; font-weight: 800; font-size: .7rem; margin-bottom: 3px; }
    .panel {
        background: white; border: 1px solid var(--line); border-radius: 18px;
        padding: 21px 23px; box-shadow: 0 5px 18px rgba(25,55,40,.035);
    }
    .prediction {
        background: linear-gradient(135deg, #e8f3eb, #f5f5e9);
        border: 1px solid #d7e8da; border-radius: 20px; padding: 25px;
    }
    .prediction-number { font-family: 'Manrope'; font-weight: 800; font-size: 2.8rem; color: #1f6b50; line-height: 1.1; }
    .small-muted { color: #7b8981; font-size: .86rem; }
    div.stButton > button {
        background: #1f6b50; color: white; border: 0; border-radius: 11px;
        padding: .65rem 1.2rem; font-weight: 700; transition: .2s;
    }
    div.stButton > button:hover { background: #174d3b; color: white; border: 0; transform: translateY(-1px); }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid var(--line); padding: 14px 17px;
        border-radius: 15px; box-shadow: 0 4px 15px rgba(25,55,40,.03);
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background: #edf1eb; border-radius: 10px 10px 0 0; padding: 10px 17px; }
    .stTabs [aria-selected="true"] { background: #dcece1 !important; color: #1f6b50 !important; }
    hr { border-color: #e5e9e3; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Data loading and the same cleaning workflow as the notebook
# ------------------------------------------------------------
def locate_csv():
    candidates = [
        Path(__file__).resolve().parent / "crop_yield.csv",
        Path.cwd() / "crop_yield.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


@st.cache_data(show_spinner=False)
def load_and_clean_data(file_bytes=None, file_name=None):
    if file_bytes is not None:
        raw = pd.read_csv(BytesIO(file_bytes))
    else:
        csv_path = locate_csv()
        if csv_path is None:
            raise FileNotFoundError(
                "crop_yield.csv nahi mili. app.py ke same folder mein CSV rakhein."
            )
        raw = pd.read_csv(csv_path)

    df = raw.copy()
    required = [
        "rainfall_mm", "fertilizer_kg", "temperature_c",
        "soil_type", "irrigation", "yield_quintal"
    ]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError("CSV mein required columns missing hain: " + ", ".join(missing_cols))

    original_rows = len(df)
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Rainfall values may contain a suffix such as "480 mm".
    df["rainfall_mm"] = (
        df["rainfall_mm"].astype(str)
        .str.replace("mm", "", case=False, regex=False)
        .str.strip()
    )
    df["rainfall_mm"] = pd.to_numeric(df["rainfall_mm"], errors="coerce")

    # Notebook rule: values above 50 are interpreted as Fahrenheit.
    df["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="coerce")
    fahrenheit_mask = df["temperature_c"] > 50
    df.loc[fahrenheit_mask, "temperature_c"] = (
        (df.loc[fahrenheit_mask, "temperature_c"] - 32) * 5 / 9
    )
    df["temperature_c"] = df["temperature_c"].round(1)

    df["fertilizer_kg"] = pd.to_numeric(df["fertilizer_kg"], errors="coerce")
    fertilizer_median = df["fertilizer_kg"].median()
    df["fertilizer_kg"] = df["fertilizer_kg"].fillna(fertilizer_median)

    df["soil_type"] = (
        df["soil_type"].fillna("Unknown").astype(str).str.strip().str.capitalize()
        .str.replace("soil", "", case=False, regex=False).str.strip()
    )
    df["soil_type"] = df["soil_type"].replace({"Loam": "Loamy", "": "Unknown"})
    df["irrigation"] = (
        df["irrigation"].fillna("No").astype(str).str.strip().str.capitalize()
        .replace({"Y": "Yes", "N": "No"})
    )
    df = df.dropna(subset=["yield_quintal", "rainfall_mm", "temperature_c"]).copy()
    df["yield_quintal"] = pd.to_numeric(df["yield_quintal"], errors="coerce")
    df = df.dropna(subset=["yield_quintal"]).copy()

    cleaning = {
        "original_rows": original_rows,
        "duplicates_removed": duplicate_count,
        "rows_after_cleaning": len(df),
        "fertilizer_median": float(fertilizer_median) if pd.notna(fertilizer_median) else 0.0,
        "fahrenheit_fixed": int(fahrenheit_mask.sum()),
        "missing_values_after": int(df.isna().sum().sum()),
    }
    return raw, df, cleaning


def prepare_features(data):
    model_df = data.copy()
    model_df["irrigation"] = model_df["irrigation"].map({"No": 0, "Yes": 1}).fillna(0)
    model_df = pd.get_dummies(model_df, columns=["soil_type"], dtype=int)
    expected = [
        "rainfall_mm", "fertilizer_kg", "temperature_c", "irrigation",
        "soil_type_Clay", "soil_type_Loamy", "soil_type_Sandy"
    ]
    for col in expected:
        if col not in model_df.columns:
            model_df[col] = 0
    X = model_df[expected]
    y = model_df["yield_quintal"]
    return X, y, expected


@st.cache_resource(show_spinner="Gradient Boosting model train ho raha hai...")
def train_model(data_fingerprint, data_json):
    data = pd.read_json(StringIO(data_json), orient="split")
    X, y, feature_names = prepare_features(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    train_r2 = r2_score(y_train, model.predict(X_train))
    test_r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    error_pct = mae / y_test.mean() * 100 if y_test.mean() else 0
    metrics = {
        "train_r2": train_r2, "test_r2": test_r2, "mae": mae,
        "rmse": rmse, "error_pct": error_pct,
    }
    importance = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
    results = pd.DataFrame({"Actual": y_test.values, "Predicted": predictions})
    return model, metrics, importance, results, feature_names


# ------------------------------------------------------------
# Sidebar and source selection
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌿 CropYield")
    st.caption("SMART AGRICULTURE ANALYTICS")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Explore Data", "Yield Predictor", "Model Insights"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**Project model**")
    st.markdown("Gradient Boosting Regressor")
    st.markdown("<span style='color:#a9c8b4;font-size:12px'>200 estimators · learning rate 0.05 · max depth 3</span>", unsafe_allow_html=True)
    st.markdown("---")
    uploaded = st.file_uploader("Upload another crop_yield.csv", type=["csv"])
    st.caption("Default dataset: crop_yield.csv (same folder as app.py)")

try:
    if uploaded is not None:
        raw_df, clean_df, cleaning_info = load_and_clean_data(uploaded.getvalue(), uploaded.name)
    else:
        raw_df, clean_df, cleaning_info = load_and_clean_data()
except Exception as exc:
    st.error(f"Dataset load nahi ho paaya: {exc}")
    st.info("app.py aur crop_yield.csv ko ek hi folder mein rakhein, phir app dobara run karein.")
    st.stop()

if clean_df.empty or len(clean_df) < 10:
    st.error("Model train karne ke liye cleaned dataset mein kam se kam 10 valid rows honi chahiye.")
    st.stop()

fingerprint = str(pd.util.hash_pandas_object(clean_df, index=True).sum())
model, metrics, importance, test_results, feature_names = train_model(
    fingerprint, clean_df.to_json(orient="split")
)

# ------------------------------------------------------------
# Reusable UI helpers
# ------------------------------------------------------------
def metric_card(label, value, note=""):
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def page_header(kicker, title, subtitle):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="small-muted" style="margin-top:-8px;margin-bottom:22px">{subtitle}</p>', unsafe_allow_html=True)


# ------------------------------------------------------------
# Pages
# ------------------------------------------------------------
if page == "Overview":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">FIELD INTELLIGENCE · DATA-DRIVEN FARMING</div>
          <h1>Grow smarter.<br>Harvest better.</h1>
          <p>Understand the patterns behind crop yield and estimate farm productivity
          using rainfall, fertilizer, temperature, soil and irrigation data.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Farm records", f"{len(clean_df):,}", "after data cleaning")
    with c2: metric_card("Average yield", f"{clean_df['yield_quintal'].mean():.1f}", "quintals per acre")
    with c3: metric_card("Best observed yield", f"{clean_df['yield_quintal'].max():.1f}", "quintals per acre")
    with c4: metric_card("Model accuracy (R²)", f"{metrics['test_r2']:.2f}", "test set score")

    st.markdown("### Your field at a glance")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Yield distribution**")
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.hist(clean_df["yield_quintal"], bins=18, edgecolor="white", linewidth=1.2)
        ax.set_xlabel("Yield (quintals per acre)")
        ax.set_ylabel("Number of farms")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Average yield by soil**")
        soil_yield = clean_df.groupby("soil_type")["yield_quintal"].mean().sort_values(ascending=False)
        st.bar_chart(soil_yield, color="#2e8b68", height=245)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    a, b = st.columns([1, 1])
    with a:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Dataset health check**")
        st.write(f"Original records: **{cleaning_info['original_rows']}**")
        st.write(f"Duplicate rows removed: **{cleaning_info['duplicates_removed']}**")
        st.write(f"Fahrenheit values converted: **{cleaning_info['fahrenheit_fixed']}**")
        st.write(f"Missing values after cleaning: **{cleaning_info['missing_values_after']}**")
        st.markdown("</div>", unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**How this prediction works**")
        st.write("1. Clean and standardize farm records.")
        st.write("2. Train a Gradient Boosting model on 80% of the data.")
        st.write("3. Evaluate it on the remaining 20%.")
        st.write("4. Use your field conditions to estimate yield.")
        st.markdown("</div>", unsafe_allow_html=True)

elif page == "Explore Data":
    page_header("DATA EXPLORER", "Know your fields", "Filter farm records, inspect patterns and review the cleaned dataset.")
    f1, f2, f3 = st.columns(3)
    soil_options = sorted(clean_df["soil_type"].dropna().unique().tolist())
    with f1:
        selected_soils = st.multiselect("Soil type", soil_options, default=soil_options)
    with f2:
        irrigation_options = sorted(clean_df["irrigation"].dropna().unique().tolist())
        selected_irrigation = st.multiselect("Irrigation", irrigation_options, default=irrigation_options)
    with f3:
        min_yield, max_yield = float(clean_df["yield_quintal"].min()), float(clean_df["yield_quintal"].max())
        yield_range = st.slider("Yield range (quintals/acre)", min_yield, max_yield, (min_yield, max_yield))

    filtered = clean_df[
        clean_df["soil_type"].isin(selected_soils)
        & clean_df["irrigation"].isin(selected_irrigation)
        & clean_df["yield_quintal"].between(yield_range[0], yield_range[1])
    ]
    st.caption(f"Showing **{len(filtered)}** of {len(clean_df)} cleaned records")
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=330)

    st.markdown("### Compare growing conditions")
    chart1, chart2 = st.columns(2)
    with chart1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Rainfall vs crop yield**")
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.scatter(filtered["rainfall_mm"], filtered["yield_quintal"], alpha=.7, s=34)
        ax.set_xlabel("Rainfall (mm)")
        ax.set_ylabel("Yield (quintals/acre)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.16)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)
    with chart2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Yield by irrigation**")
        if not filtered.empty:
            st.bar_chart(filtered.groupby("irrigation")["yield_quintal"].mean(), color="#d1a24b", height=280)
        else:
            st.info("Selected filters ke liye records nahi mile.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Data preparation log")
    log_df = pd.DataFrame({
        "Cleaning step": ["Duplicate rows", "Rainfall units", "Temperature", "Fertilizer gaps", "Soil labels", "Target gaps"],
        "Action": [
            f"{cleaning_info['duplicates_removed']} duplicate rows removed",
            "Removed 'mm' suffix and converted to numeric",
            f"{cleaning_info['fahrenheit_fixed']} values above 50 converted from °F to °C",
            f"Missing values filled with median ({cleaning_info['fertilizer_median']:.1f} kg)",
            "Standardized capitalization and soil names",
            "Rows without yield removed",
        ],
    })
    st.dataframe(log_df, use_container_width=True, hide_index=True)

elif page == "Yield Predictor":
    page_header("PREDICT YOUR HARVEST", "What could your field yield?", "Enter the field conditions below to get an estimated crop yield from the trained model.")
    with st.form("yield_prediction_form"):
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### 01 — Growing conditions")
        x1, x2, x3 = st.columns(3)
        with x1:
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=3000.0, value=650.0, step=10.0)
            fertilizer = st.number_input("Fertilizer (kg)", min_value=0.0, max_value=2000.0, value=120.0, step=5.0)
        with x2:
            temperature = st.number_input("Temperature (°C)", min_value=-5.0, max_value=55.0, value=29.0, step=0.5)
            soil = st.selectbox("Soil type", ["Clay", "Loamy", "Sandy"])
        with x3:
            irrigation = st.selectbox("Irrigation available?", ["Yes", "No"])
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            st.caption("Prediction unit: quintals per acre")
        submitted = st.form_submit_button("✨  Predict crop yield", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        input_row = pd.DataFrame([{
            "rainfall_mm": rainfall,
            "fertilizer_kg": fertilizer,
            "temperature_c": temperature,
            "irrigation": 1 if irrigation == "Yes" else 0,
            "soil_type_Clay": 1 if soil == "Clay" else 0,
            "soil_type_Loamy": 1 if soil == "Loamy" else 0,
            "soil_type_Sandy": 1 if soil == "Sandy" else 0,
        }], columns=feature_names)
        predicted_yield = float(model.predict(input_row)[0])
        st.markdown("")
        st.markdown(
            f"""<div class="prediction">
            <div class="section-kicker">YOUR ESTIMATED HARVEST</div>
            <div class="prediction-number">{predicted_yield:.1f}</div>
            <div style="font-weight:700;color:#315e49">quintals per acre</div>
            <p class="small-muted" style="margin-top:12px">Model estimate based on the conditions you entered.
            Actual yield can vary with seed variety, pests, farm practices and local conditions.</p>
            </div>""",
            unsafe_allow_html=True,
        )
        average = float(clean_df["yield_quintal"].mean())
        difference = predicted_yield - average
        st.markdown("")
        if difference >= 0:
            st.success(f"Your estimate is {difference:.1f} quintals/acre above the dataset average ({average:.1f}).")
        else:
            st.info(f"Your estimate is {abs(difference):.1f} quintals/acre below the dataset average ({average:.1f}).")
        with st.expander("See the conditions used"):
            st.write({
                "Rainfall (mm)": rainfall,
                "Fertilizer (kg)": fertilizer,
                "Temperature (°C)": temperature,
                "Soil type": soil,
                "Irrigation": irrigation,
            })
    else:
        st.markdown("")
        st.info("Field details fill karke **Predict crop yield** button dabayein.")

elif page == "Model Insights":
    page_header("MODEL PERFORMANCE", "Inside the intelligence", "See how the Gradient Boosting model performs and which inputs influence its predictions.")
    m1, m2, m3, m4 = st.columns(4)
    with m1: metric_card("Train R²", f"{metrics['train_r2']:.3f}", "training data")
    with m2: metric_card("Test R²", f"{metrics['test_r2']:.3f}", "unseen test data")
    with m3: metric_card("Mean absolute error", f"{metrics['mae']:.2f}", "quintals per acre")
    with m4: metric_card("RMSE", f"{metrics['rmse']:.2f}", "quintals per acre")

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**What drives the prediction?**")
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.barh(importance.index, importance.values)
        ax.set_xlabel("Feature importance")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.16)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Predicted vs actual yield**")
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.scatter(test_results["Actual"], test_results["Predicted"], alpha=.72, s=38)
        low = min(test_results.min().min(), test_results.max().min())
        high = max(test_results.max().max(), test_results.max().max())
        ax.plot([low, high], [low, high], linestyle="--", linewidth=1.5)
        ax.set_xlabel("Actual yield")
        ax.set_ylabel("Predicted yield")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.16)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Evaluation summary")
    st.write(f"- Test error is approximately **{metrics['error_pct']:.1f}%** of the average actual yield.")
    st.write("- Train/test split: **80% / 20%**, with `random_state=42`.")
    st.write("- Algorithm: **GradientBoostingRegressor** with 200 estimators, learning rate 0.05 and max depth 3.")
    st.caption("Feature importance indicates how much the model used each input; it does not prove cause-and-effect.")

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#87938b;font-size:12px'>CROPYIELD ANALYTICS · Built with Streamlit & Gradient Boosting · For learning and decision support</div>",
    unsafe_allow_html=True,
)
