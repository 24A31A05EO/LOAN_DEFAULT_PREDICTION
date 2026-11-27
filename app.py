
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from prediction_utils import predict_applicants


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
DATASET_DIR = BASE_DIR / "dataset"

MODEL_PATH = MODEL_DIR / "final_xgboost.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "final_preprocessor.pkl"
THRESHOLD_PATH = MODEL_DIR / "decision_threshold.json"

SAMPLE_PATH = REPORT_DIR / "sample_applicant_input.csv"
DATASET_PATH = DATASET_DIR / "application_train.csv"

st.set_page_config(
    page_title="Loan Risk Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROFESSIONAL UI DESIGN
# ============================================================

st.markdown("""
<style>
/* ============================================================
   FINTECH DESIGN SYSTEM — applied consistently across all pages
   ============================================================ */

:root {
    --ink: #20213A;
    --muted: #73758D;
    --purple: #7567E8;
    --purple-dark: #5B4ED0;
    --lavender: #F2F0FF;
    --surface: #FFFFFF;
    --line: #E9E7F3;
    --green: #28B987;
    --red: #F06468;
}

.stApp {
    background: #F6F6FB;
    color: var(--ink);
}

.block-container {
    max-width: 1500px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: var(--ink) !important;
    font-weight: 720 !important;
    letter-spacing: -0.35px;
}

h1 { font-size: clamp(1.8rem, 3vw, 2.35rem) !important; }
h2 { font-size: 1.55rem !important; }
h3 { font-size: 1.15rem !important; }

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #666982;
    line-height: 1.65;
}

/* Sidebar: light lavender navigation panel */
[data-testid="stSidebar"] {
    background: #F0EEFF;
    border-right: 1px solid #E5E1FA;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {
    color: #555674 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #272545 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    color: #77758F !important;
    font-size: 0.72rem;
    font-weight: 750;
    letter-spacing: 1px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 7px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
    background: transparent;
    border-radius: 12px;
    padding: 10px 12px;
    transition: background 0.15s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: #E5E1FF;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label p {
    color: #343251 !important;
    font-weight: 600;
}

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #E5F8F0 !important;
    border: 1px solid #C8EEDD !important;
    border-radius: 12px;
}

[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #167B58 !important;
}

[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #E8E5F5;
    border-radius: 14px;
    padding: 15px;
    box-shadow: 0 3px 12px rgba(46, 39, 94, 0.04);
}

[data-testid="stSidebar"] [data-testid="stMetricLabel"],
[data-testid="stSidebar"] [data-testid="stMetricLabel"] * {
    color: #77758F !important;
}

[data-testid="stSidebar"] [data-testid="stMetricValue"],
[data-testid="stSidebar"] [data-testid="stMetricValue"] * {
    color: #302B67 !important;
    font-weight: 750 !important;
}

[data-testid="stSidebar"] .stButton > button {
    background: #FFFFFF !important;
    color: #5146B8 !important;
    border: 1px solid #DCD7FA !important;
    border-radius: 11px;
    font-weight: 700;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: #E8E4FF !important;
    color: #40359F !important;
}

/* KPI cards and data panels */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 4px 16px rgba(43, 39, 82, 0.045);
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: #777991 !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #28264C !important;
    font-weight: 760 !important;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    border-radius: 11px !important;
    min-height: 42px;
    font-weight: 650 !important;
    transition: all 0.15s ease;
}

button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"],
button[kind="primary"] {
    background-color: #7567E8 !important;
    color: #FFFFFF !important;
    border: 1px solid #7567E8 !important;
}

button[data-testid="stBaseButton-primary"] *,
button[data-testid="stBaseButton-primaryFormSubmit"] *,
button[kind="primary"] * {
    color: #FFFFFF !important;
}

button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
button[kind="primary"]:hover {
    background-color: #5B4ED0 !important;
    color: #FFFFFF !important;
    border-color: #5B4ED0 !important;
}

button[data-testid="stBaseButton-secondary"],
button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #5146B8 !important;
    border: 1px solid #DED9FA !important;
}

button[data-testid="stBaseButton-secondary"] *,
button[kind="secondary"] * {
    color: #5146B8 !important;
}

button[data-testid="stBaseButton-secondary"]:hover,
button[kind="secondary"]:hover {
    background-color: #F0EEFF !important;
    color: #40359F !important;
}


/* Welcome page GET STARTED button only */
div[class*="st-key-welcome_get_started"] button {
    background-color: #5142C8 !important;
    background-image: none !important;
    color: #FFFFFF !important;
    border: 2px solid #5142C8 !important;
    border-radius: 12px !important;
    min-height: 50px !important;
    font-size: 16px !important;
    font-weight: 800 !important;
    opacity: 1 !important;
    box-shadow: 0 5px 14px rgba(81, 66, 200, 0.22) !important;
}

div[class*="st-key-welcome_get_started"] button p,
div[class*="st-key-welcome_get_started"] button span {
    color: #FFFFFF !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

div[class*="st-key-welcome_get_started"] button:hover {
    background-color: #3F32A8 !important;
    color: #FFFFFF !important;
    border-color: #3F32A8 !important;
    box-shadow: 0 7px 18px rgba(63, 50, 168, 0.28) !important;
}

div[class*="st-key-welcome_get_started"] button:focus,
div[class*="st-key-welcome_get_started"] button:active {
    color: #FFFFFF !important;
    border-color: #3F32A8 !important;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"],
.stDateInput input {
    border-radius: 10px !important;
}

[data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #E9E7F3;
}

[data-baseweb="tab"] {
    background: #EFEDFA;
    border-radius: 10px 10px 0 0;
    color: #65627F;
    padding: 10px 16px;
}

[data-baseweb="tab"][aria-selected="true"] {
    background: #7567E8;
    color: #FFFFFF;
}

/* Home feature cards */
.feature-card {
    background: #FFFFFF;
    border: 1px solid #E9E7F3;
    border-radius: 18px;
    padding: 24px;
    min-height: 175px;
    box-shadow: 0 5px 18px rgba(43, 39, 82, 0.045);
}

.feature-card h3 {
    color: #302B67 !important;
    font-size: 20px;
}

.feature-card p {
    color: #77758F !important;
    line-height: 1.6;
}

/* Welcome hero */
.hero {
    min-height: 490px;
    border-radius: 22px;
    background-color: #342E70;
    background-image:
        linear-gradient(115deg, rgba(34, 29, 86, 0.76), rgba(95, 81, 194, 0.48)),
        url("https://images.unsplash.com/photo-1486406146926-c627a92ad1ab?auto=format&fit=crop&w=2000&q=85");
    background-size: 100% 100%;
    background-repeat: no-repeat;
    background-position: center center;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 40px;
    box-shadow: 0 12px 34px rgba(49, 42, 117, 0.12);
}

.hero-label {
    color: #E7E4FF;
    letter-spacing: 4px;
    font-size: 13px;
    font-weight: 750;
    margin-bottom: 18px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: clamp(36px, 5vw, 60px);
    font-weight: 850 !important;
    line-height: 1.15;
}

.hero p {
    color: #F5F3FF !important;
    font-size: 18px;
    max-width: 760px;
    line-height: 1.8;
}

/* Consistent compact page banners across every internal page */
.page-banner {
    min-height: 155px;
    border-radius: 18px;
    padding: 30px 34px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    background-color: #40387F;
    background-size: cover;
    background-position: center;
    margin-bottom: 25px;
    box-shadow: 0 7px 22px rgba(49, 42, 117, 0.09);
}

.page-banner h1 {
    color: #FFFFFF !important;
    font-size: 30px;
    margin: 0;
}

.page-banner p {
    color: #F0EDFF !important;
    font-size: 15px;
    margin-top: 8px;
}

/* Separators and footer */
hr {
    border-color: #E8E5F2 !important;
}

footer {
    visibility: hidden;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem;
    }
    .hero {
        min-height: 390px;
        padding: 24px;
    }
    .page-banner {
        min-height: 130px;
        padding: 22px;
    }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "Welcome"

if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = None

if "prediction_threshold" not in st.session_state:
    st.session_state.prediction_threshold = None

if "prediction_source" not in st.session_state:
    st.session_state.prediction_source = None


def navigate(page):
    st.session_state.page = page


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_artifacts():

    required_files = [
        MODEL_PATH,
        PREPROCESSOR_PATH,
        THRESHOLD_PATH
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required model file is missing: {path.name}"
            )

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold = float(json.load(file)["threshold"])

    if not 0 < threshold < 1:
        raise ValueError("Saved decision threshold is invalid.")

    return model, preprocessor, threshold


try:
    model, preprocessor, default_threshold = load_artifacts()

except Exception as error:
    st.error(f"Application could not load its model: {error}")
    st.stop()


# ============================================================
# 5. SAMPLE CSV MANAGEMENT
# ============================================================

@st.cache_data
def get_sample_data():

    # Use existing sample file first
    if SAMPLE_PATH.exists():

        try:
            sample = pd.read_csv(SAMPLE_PATH)

            if not sample.empty:
                return sample

        except Exception:
            pass

    # Recreate the sample file from the original dataset
    if DATASET_PATH.exists():

        try:
            sample = pd.read_csv(DATASET_PATH, nrows=5)

            sample = sample.drop(
                columns=["TARGET", "SK_ID_CURR"],
                errors="ignore"
            )

            SAMPLE_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            sample.to_csv(SAMPLE_PATH, index=False)

            return sample

        except Exception:
            return None

    return None


sample_data = get_sample_data()


# ============================================================
# 6. COMMON HELPER FUNCTIONS
# ============================================================

def page_banner(title, description, image_url):

    safe_url = image_url.replace('"', "")

    st.markdown(
        f"""
        <div class="page-banner"
        style="
        background-image:
        linear-gradient(
            rgba(10, 30, 55, 0.60),
            rgba(10, 30, 55, 0.72)
        ),
        url('{safe_url}');
        ">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def validate_local_image(filename):

    image_path = REPORT_DIR / filename

    if not image_path.exists():
        return None

    try:
        with Image.open(image_path) as image:
            image.verify()

        return image_path

    except Exception:
        return None


def show_report_image(filename, caption):

    image_path = validate_local_image(filename)

    if image_path is not None:

        st.image(
            str(image_path),
            caption=caption,
            use_container_width=True
        )

        return True

    st.warning(
        f"{caption}: The report image is unavailable. "
        "The numerical results and other available reports can "
        "still be viewed in this application."
    )

    return False


def safe_number(data, column, fallback=0.0):

    if column not in data.columns:
        return fallback

    value = data[column].iloc[0]

    if pd.isna(value):
        return fallback

    return float(value)


def show_prediction_results(results, threshold):

    total = len(results)

    high_risk = (
        results["Risk_Category"] == "High Risk"
    ).sum()

    low_risk = total - high_risk

    st.markdown("## Risk Assessment Results")

    c1, c2, c3 = st.columns(3)

    c1.metric("Applicants Analyzed", f"{total:,}")
    c2.metric("High Risk Applicants", f"{high_risk:,}")
    c3.metric("Low Risk Applicants", f"{low_risk:,}")

    st.markdown("### Applicant Results")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    chart_data = pd.DataFrame({
        "Risk Category": ["High Risk", "Low Risk"],
        "Applicants": [high_risk, low_risk]
    })

    st.markdown("### Applicant Risk Distribution")

    st.bar_chart(
        chart_data.set_index("Risk Category")
    )

    csv_data = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Assessment Results",
        data=csv_data,
        file_name="loan_risk_assessment_results.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True
    )

    st.caption(
        f"Decision threshold used: {threshold:.2f}. "
        "Predictions are estimates and should not be treated "
        "as guaranteed lending decisions."
    )


# ============================================================
# 7. WELCOME PAGE
# ============================================================

if st.session_state.page == "Welcome":

    st.html("""
    <div class="hero">

        <div class="hero-label">
            INTELLIGENT FINANCIAL ANALYTICS
        </div>

        <h1>
            LOAN DEFAULT RISK<br>
            PREDICTION
        </h1>

        <p>
            Assess applicant profiles, estimate payment-difficulty
            risk, and explore data-driven financial insights.
        </p>

    </div>
    """)

    st.write("")

    _, center, _ = st.columns([1, 1.2, 1])

    with center:

        if st.button(
            "GET STARTED  →",
            type="primary",
            use_container_width=True,
            key="welcome_get_started"
        ):

            navigate("Home")
            st.rerun()

    st.write("")

    st.markdown(
        "<center>Python &nbsp; | &nbsp; Machine Learning "
        "&nbsp; | &nbsp; XGBoost &nbsp; | &nbsp; Streamlit</center>",
        unsafe_allow_html=True
    )


# ============================================================
# 8. MAIN APPLICATION
# ============================================================

else:

    pages = [
        "Home",
        "Dashboard",
        "Applicant Risk Analysis",
        "Model Insights",
        "System & Methodology"
    ]

    with st.sidebar:

        st.markdown("## 🏦 Loan Risk Analytics")
        st.caption("Financial Risk Assessment Platform")

        st.divider()

        selected_page = st.radio(
            "APPLICATION MENU",
            pages,
            index=pages.index(st.session_state.page)
        )

        if selected_page != st.session_state.page:

            navigate(selected_page)
            st.rerun()

        st.divider()

        st.markdown("### SYSTEM STATUS")

        st.success("Prediction Model Active")

        st.metric(
            "Decision Threshold",
            f"{default_threshold:.2f}"
        )

        if st.button(
            "← Welcome Screen",
            use_container_width=True
        ):

            navigate("Welcome")
            st.rerun()


    # ========================================================
    # 9. HOME PAGE
    # ========================================================

    if st.session_state.page == "Home":

        page_banner(
            "Welcome to Loan Risk Analytics",
            "Your financial applicant assessment workspace.",
            "https://images.unsplash.com/photo-1486406146926-c627a92ad1ab?auto=format&fit=crop&w=1800&q=85"
        )

        st.markdown("## What would you like to do?")

        st.caption(
            "Choose a service to continue."
        )

        cards = [
            (
                "📊",
                "Dashboard",
                "View historical loan statistics, "
                "risk distribution and key indicators.",
                "Dashboard"
            ),
            (
                "🔍",
                "Applicant Risk Analysis",
                "Analyze an applicant or assess "
                "multiple applicants using a CSV file.",
                "Applicant Risk Analysis"
            ),
            (
                "📈",
                "Model Insights",
                "Explore model comparison, "
                "ROC curves and evaluation metrics.",
                "Model Insights"
            ),
            (
                "⚙️",
                "System & Methodology",
                "View system information, "
                "data processing and methodology.",
                "System & Methodology"
            )
        ]

        for start in [0, 2]:

            columns = st.columns(2)

            for column, card in zip(
                columns,
                cards[start:start + 2]
            ):

                icon, title, description, destination = card

                with column:

                    st.markdown(
                        f"""
                        <div class="feature-card">
                            <h3>{icon} {title}</h3>
                            <p>{description}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    if st.button(
                        f"Open {title} →",
                        key=f"home_{destination}",
                        use_container_width=True
                    ):

                        navigate(destination)
                        st.rerun()

        st.divider()

        st.markdown("## Platform at a Glance")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Historical Loans Analyzed",
            "307,511"
        )

        c2.metric(
            "Applicant Information Fields",
            "120"
        )

        c3.metric(
            "Prediction Engine",
            "XGBoost"
        )

        c4.metric(
            "Test ROC-AUC",
            "76.03%"
        )

        st.info(
            "Start with Applicant Risk Analysis to try the "
            "prediction system using the included demo applicants."
        )


    # ========================================================
    # 10. DASHBOARD
    # ========================================================

    elif st.session_state.page == "Dashboard":

        page_banner(
            "Financial Risk Dashboard",
            "A snapshot of historical applicant data and model results.",
            "https://images.unsplash.com/photo-1460925895917-afdab827c52f?auto=format&fit=crop&w=1800&q=85"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Historical Loans Analyzed",
            "307,511"
        )

        c2.metric(
            "Applicant Information Fields",
            "120"
        )

        c3.metric(
            "Positive Payment-Difficulty Cases",
            "24,825"
        )

        c4.metric(
            "Test ROC-AUC",
            "76.03%"
        )

        st.divider()

        st.markdown("## Platform Overview")

        st.write(
            "The platform analyzes applicant information and estimates "
            "the likelihood of payment difficulties using a trained "
            "XGBoost machine learning model."
        )

        st.warning(
            "A positive target in the source dataset represents "
            "payment difficulties. It is not necessarily a confirmed "
            "loan default."
        )

        left, right = st.columns(2)

        with left:

            st.markdown("### Payment-Difficulty Distribution")

            if not show_report_image(
                "target_distribution.png",
                "Historical target distribution"
            ):

                fallback = pd.DataFrame({
                    "Applicant Category": [
                        "No payment difficulties",
                        "Payment difficulties"
                    ],
                    "Applicants": [
                        282686,
                        24825
                    ]
                })

                st.bar_chart(
                    fallback.set_index("Applicant Category")
                )

        with right:

            st.markdown("### Data Quality Analysis")

            if not show_report_image(
                "missing_values.png",
                "Missing-value analysis"
            ):

                missing_report = (
                    REPORT_DIR / "missing_value_report.csv"
                )

                if missing_report.exists():

                    try:

                        missing_df = pd.read_csv(missing_report)

                        st.dataframe(
                            missing_df.head(10),
                            use_container_width=True,
                            hide_index=True
                        )

                    except Exception:
                        st.info(
                            "Detailed missing-value data is not available."
                        )

                else:

                    st.info(
                        "The missing-value report is not available."
                    )

        st.divider()

        st.markdown("## Final Model Indicators")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Accuracy", "71.02%")
        m2.metric("Precision", "17.14%")
        m3.metric("Recall", "67.53%")
        m4.metric("F1 Score", "27.34%")

        st.caption(
            "Evaluation metrics are calculated on the held-out test dataset."
        )


    # ========================================================
    # 11. APPLICANT RISK ANALYSIS
    # ========================================================

    elif st.session_state.page == "Applicant Risk Analysis":

        page_banner(
            "Applicant Risk Analysis",
            "Evaluate applicant profiles and generate risk estimates.",
            "https://images.unsplash.com/photo-1554224155-6726b3ff858f?auto=format&fit=crop&w=1800&q=85"
        )

        active_threshold = st.slider(
            "Risk Classification Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(
                np.clip(default_threshold, 0.05, 0.95)
            ),
            step=0.01,
            help=(
                "An applicant with a risk score at or above "
                "this threshold is classified as High Risk."
            )
        )

        st.caption(
            "Changing this threshold changes the risk category, "
            "not the model's underlying probability."
        )

        single_tab, batch_tab = st.tabs([
            "Single Applicant",
            "Multiple Applicants"
        ])


        # ----------------------------------------------------
        # SINGLE APPLICANT
        # ----------------------------------------------------

        with single_tab:

            st.markdown("## Individual Applicant Simulator")

            st.write(
                "Start with a demo applicant profile and adjust "
                "the financial details to explore the model."
            )

            if sample_data is None:

                st.error(
                    "The demo applicant data is unavailable. "
                    "Please restore the sample CSV or original dataset."
                )

            else:

                st.success(
                    "Demo applicant profile loaded successfully."
                )

                with st.form("single_applicant_form"):

                    left, right = st.columns(2)

                    with left:

                        income = st.number_input(
                            "Annual Applicant Income",
                            min_value=0.0,
                            value=max(
                                0.0,
                                safe_number(
                                    sample_data,
                                    "AMT_INCOME_TOTAL"
                                )
                            ),
                            step=10000.0
                        )

                        credit = st.number_input(
                            "Requested Loan Amount",
                            min_value=0.0,
                            value=max(
                                0.0,
                                safe_number(
                                    sample_data,
                                    "AMT_CREDIT"
                                )
                            ),
                            step=10000.0
                        )

                    with right:

                        annuity = st.number_input(
                            "Annual Loan Repayment (EMI)",
                            min_value=0.0,
                            value=max(
                                0.0,
                                safe_number(
                                    sample_data,
                                    "AMT_ANNUITY"
                                )
                            ),
                            step=5000.0
                        )

                        external_score = st.slider(
                            "External Credit Bureau Score",
                            min_value=0.0,
                            max_value=1.0,
                            value=float(
                                np.clip(
                                    safe_number(
                                        sample_data,
                                        "EXT_SOURCE_2",
                                        0.5
                                    ),
                                    0.0,
                                    1.0
                                )
                            ),
                            step=0.01
                        )

                    submitted = st.form_submit_button(
                        "Analyze Applicant",
                        type="primary",
                        use_container_width=True
                    )

                if submitted:

                    applicant = sample_data.iloc[[0]].copy()

                    applicant.loc[:, "AMT_INCOME_TOTAL"] = income
                    applicant.loc[:, "AMT_CREDIT"] = credit
                    applicant.loc[:, "AMT_ANNUITY"] = annuity
                    applicant.loc[:, "EXT_SOURCE_2"] = external_score

                    try:

                        result = predict_applicants(
                            applicant,
                            model,
                            preprocessor,
                            active_threshold
                        )

                        st.divider()

                        st.markdown("## Risk Assessment Result")

                        score = result[
                            "Default_Risk_Probability"
                        ].iloc[0]

                        category = result[
                            "Risk_Category"
                        ].iloc[0]

                        c1, c2 = st.columns(2)

                        c1.metric(
                            "Estimated Payment-Difficulty Risk",
                            f"{score:.2f}%"
                        )

                        c2.metric(
                            "Risk Classification",
                            category
                        )

                        if category == "High Risk":

                            st.warning(
                                "The model classifies this demo applicant "
                                "as High Risk at the selected threshold."
                            )

                        else:

                            st.success(
                                "The model classifies this demo applicant "
                                "as Low Risk at the selected threshold."
                            )

                        st.caption(
                            "This simulator modifies four fields in a "
                            "sample applicant profile. Other applicant "
                            "features remain at their sample values. "
                            "It is a demonstration, not a complete "
                            "individual loan application."
                        )

                    except Exception as error:

                        st.error(
                            f"Applicant assessment failed: {error}"
                        )


        # ----------------------------------------------------
        # BATCH APPLICANT ASSESSMENT
        # ----------------------------------------------------

        with batch_tab:

            st.markdown("## Multiple Applicant Assessment")

            st.write(
                "Upload a CSV containing applicant information "
                "or load the included demo applicants."
            )

            if sample_data is not None:

                csv_bytes = sample_data.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "⬇ Download Sample Applicant CSV",
                    data=csv_bytes,
                    file_name="sample_applicant_input.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True
                )

                st.caption(
                    "The template contains the required model input "
                    "columns. Keep the original column headers unchanged."
                )

            else:

                st.error(
                    "Sample CSV is unavailable. Please check the "
                    "reports folder and dataset."
                )

            st.divider()

            uploaded_file = st.file_uploader(
                "Upload Applicant CSV",
                type=["csv"],
                help="Upload a CSV with the required applicant features."
            )

            demo_button = st.button(
                "Load Demo Applicants and Predict",
                use_container_width=True
            )

            predict_button = st.button(
                "Predict Uploaded Applicants",
                type="primary",
                use_container_width=True,
                disabled=uploaded_file is None
            )

            input_data = None
            prediction_source = None

            if demo_button:

                if sample_data is not None:

                    input_data = sample_data.copy()
                    prediction_source = "Demo Applicants"

                else:

                    st.error(
                        "Demo applicants could not be loaded."
                    )

            elif predict_button and uploaded_file is not None:

                if uploaded_file.size > 50 * 1024 * 1024:

                    st.error(
                        "File is too large. Maximum supported size is 50 MB."
                    )

                else:

                    try:

                        input_data = pd.read_csv(uploaded_file)
                        prediction_source = "Uploaded CSV"

                    except UnicodeDecodeError:

                        st.error(
                            "Please upload a UTF-8 encoded CSV file."
                        )

                    except pd.errors.ParserError:

                        st.error(
                            "The uploaded CSV format is invalid."
                        )

                    except Exception as error:

                        st.error(
                            f"Could not read the uploaded file: {error}"
                        )

            if input_data is not None:

                try:

                    st.write(
                        f"Applicants ready for assessment: "
                        f"**{len(input_data):,}**"
                    )

                    with st.spinner(
                        "Analyzing applicant information..."
                    ):

                        results = predict_applicants(
                            input_data,
                            model,
                            preprocessor,
                            active_threshold
                        )

                    st.session_state.prediction_results = results

                    st.session_state.prediction_threshold = (
                        active_threshold
                    )

                    st.session_state.prediction_source = (
                        prediction_source
                    )

                    st.success(
                        f"{len(results):,} applicant records analyzed successfully."
                    )

                except ValueError as error:

                    st.error(
                        f"Input validation failed: {error}"
                    )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

            if st.session_state.prediction_results is not None:

                st.divider()

                st.caption(
                    f"Latest assessment source: "
                    f"{st.session_state.prediction_source}"
                )

                show_prediction_results(
                    st.session_state.prediction_results,
                    st.session_state.prediction_threshold
                )


    # ========================================================
    # 12. MODEL INSIGHTS
    # ========================================================

    elif st.session_state.page == "Model Insights":

        page_banner(
            "Model Insights",
            "Compare machine learning models and examine predictive performance.",
            "https://images.unsplash.com/photo-1460925895917-afdab827c52f?auto=format&fit=crop&w=1800&q=85"
        )

        comparison_path = (
            REPORT_DIR / "final_model_comparison.csv"
        )

        if not comparison_path.exists():

            comparison_path = (
                REPORT_DIR / "model_comparison.csv"
            )

        st.markdown("## Model Comparison")
        st.caption(
            "Validation set performance across all six candidate algorithms."
        )

        if comparison_path.exists():

            try:

                comparison_df = pd.read_csv(comparison_path)

                st.dataframe(
                    comparison_df,
                    use_container_width=True,
                    hide_index=True
                )

            except Exception:

                st.warning(
                    "The model comparison report could not be read."
                )

        else:

            st.warning(
                "The model comparison CSV is not available."
            )

        st.divider()

        st.markdown("## Performance Visualizations")

        show_report_image(
            "model_comparison.png",
            "Comparison of trained machine learning models"
        )

        left, right = st.columns(2)

        with left:

            show_report_image(
                "roc_curve_comparison.png",
                "ROC curve comparison"
            )

        with right:

            show_report_image(
                "precision_recall_comparison.png",
                "Precision-recall curve comparison"
            )

        st.divider()

        st.markdown("## Final XGBoost Evaluation")
        st.caption(
            "Final held-out test set performance of the selected XGBoost model."
        )

        metrics = pd.DataFrame({
            "Evaluation Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "F2 Score",
                "ROC-AUC",
                "PR-AUC"
            ],
            "Test Result": [
                "71.02%",
                "17.14%",
                "67.53%",
                "27.34%",
                "42.53%",
                "76.03%",
                "24.73%"
            ]
        })

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "The data has an imbalanced target distribution. "
            "The model identifies many payment-difficulty cases, "
            "but precision is limited and false positives occur. "
            "It should not be used as the sole basis for lending decisions."
        )


    # ========================================================
    # 13. SYSTEM & METHODOLOGY
    # ========================================================

    elif st.session_state.page == "System & Methodology":

        page_banner(
            "System & Methodology",
            "Technical information about the loan risk assessment platform.",
            "https://images.unsplash.com/photo-1451187580459-43490279c0fa?auto=format&fit=crop&w=1800&q=85"
        )

        st.markdown("## Platform Overview")

        st.write(
            "Loan Risk Analytics is a machine learning application "
            "that estimates payment-difficulty risk from applicant "
            "information using a trained XGBoost model."
        )

        st.markdown("## Data Source")

        st.write(
            "The application uses the Home Credit Default Risk "
            "application training dataset."
        )

        st.markdown("## Technology Stack")

        technologies = [
            ("Programming Language", "Python"),
            ("Data Processing", "Pandas and NumPy"),
            ("Machine Learning", "Scikit-learn and XGBoost"),
            ("Application Interface", "Streamlit"),
            ("Data Visualization", "Matplotlib and Seaborn"),
            ("Model Storage", "Joblib")
        ]

        st.table(
            pd.DataFrame(
                technologies,
                columns=["Component", "Technology"]
            )
        )

        st.markdown("## Assessment Workflow")

        workflow = [
            "Applicant information is received.",
            "Input columns are validated.",
            "Missing values and categorical data are processed.",
            "The trained XGBoost model generates a risk probability.",
            "The decision threshold determines the risk category.",
            "Results are displayed and can be downloaded."
        ]

        for number, step in enumerate(workflow, start=1):

            st.markdown(
                f"**Step {number}** — {step}"
            )

        st.markdown("## Model Information")

        st.write(
            f"Selected algorithm: XGBoost"
        )

        st.write(
            f"Saved classification threshold: {default_threshold:.2f}"
        )

        st.write(
            "The final threshold was selected using validation data "
            "with F2-score as the optimization metric."
        )

        st.markdown("## Important Limitations")

        st.write(
            "- A model prediction is an estimate, not a guarantee."
        )

        st.write(
            "- The dataset's positive class represents payment difficulties."
        )

        st.write(
            "- The model has limited precision and can generate false positives."
        )

        st.write(
            "- The application is a demonstration tool and does not "
            "replace responsible credit assessment or human review."
        )


    # ========================================================
    # 14. FOOTER
    # ========================================================

    st.divider()

    st.caption(
        "LOAN RISK ANALYTICS  |  Financial Risk Assessment Platform"
    )



