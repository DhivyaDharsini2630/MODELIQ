import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import shap

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="MODELIQ | ML Reliability Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM THEME
# =========================================================

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #07111f 0%, #0b1728 55%, #101d32 100%);
        color: #F8FAFC;
    }

    [data-testid="stSidebar"] {
        background: #0b1626;
        border-right: 1px solid rgba(148, 163, 184, 0.18);
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] div[role="radiogroup"] label,
    [data-testid="stSidebar"] div[role="radiogroup"] label p {
        color: #F8FAFC !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label {
        font-weight: 600 !important;
        padding: 7px 9px;
        border-radius: 8px;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(56, 189, 248, 0.12);
    }

    .brand {
        font-size: 30px;
        font-weight: 800;
        letter-spacing: 1.5px;
        color: #F8FAFC;
    }

    .brand-accent {
        color: #38BDF8;
    }

    .tagline {
        color: #94A3B8;
        font-size: 11px;
        letter-spacing: 1.2px;
        margin-top: -5px;
    }

    .main-title {
        color: #F8FAFC;
        font-size: 34px;
        font-weight: 800;
        letter-spacing: 0.3px;
        margin-bottom: 4px;
    }

    .subtitle {
        color: #AFC0D4;
        font-size: 15px;
        margin-bottom: 24px;
    }

    .section-title {
        color: #38BDF8;
        font-size: 19px;
        font-weight: 700;
        margin-top: 12px;
    }

    div[data-testid="stMetric"] {
        background: rgba(20, 39, 62, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        padding: 15px;
        border-radius: 12px;
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        background: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #3B82F6 !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
    }

    .stButton > button p,
    .stDownloadButton > button p,
    .stDownloadButton > button span {
        color: #FFFFFF !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
    }

    h1, h2, h3, h4, p, label {
        color: #F8FAFC;
    }

    .small-note {
        color: #AFC0D4;
        font-size: 13px;
    }

/* FIX TEXT VISIBILITY INSIDE STREAMLIT BOXES */

/* Information, success, warning and error messages */
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    color: #172033 !important;
}

/* Overview information cards */
[data-testid="stAlert"] {
    background-color: #E8F1FC !important;
    border-radius: 12px !important;
}

/* General text inside bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] p,
[data-testid="stVerticalBlockBorderWrapper"] span {
    color: #172033 !important;
}

/* Keep headings readable */
[data-testid="stAlert"] strong {
    color: #0F172A !important;
}
/* UPLOAD BUTTON TEXT VISIBILITY FIX */
[data-testid="stFileUploader"] button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #3B82F6 !important;
}

[data-testid="stFileUploader"] button p,
[data-testid="stFileUploader"] button span,
[data-testid="stFileUploader"] button div {
    color: #FFFFFF !important;
}

[data-testid="stFileUploader"] section {
    color: #F8FAFC !important;
}

[data-testid="stFileUploader"] small {
    color: #CBD5E1 !important;
}

/* ==========================================
   MODELIQ PREMIUM OVERVIEW DASHBOARD
   ========================================== */

@keyframes sparkleDrift {
    0% {
        background-position: 0 0, 0 0, 0 0;
    }
    50% {
        background-position: 100px -120px, -80px 100px, 50px 80px;
    }
    100% {
        background-position: 0 -240px, 0 200px, 0 160px;
    }
}

@keyframes glowPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.12);
    }
    50% {
        box-shadow: 0 0 25px rgba(139, 92, 246, 0.30);
    }
}

@keyframes floatCard {
    0%, 100% {
        transform: translateY(0);
    }
    50% {
        transform: translateY(-5px);
    }
}

/* Glitter effect only when Overview is displayed */
.stApp:has(.overview-hero)::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.48;
    background-image:
        radial-gradient(2px 2px at 20px 30px, #ffffff 98%, transparent),
        radial-gradient(2px 2px at 150px 100px, #38BDF8 98%, transparent),
        radial-gradient(1.5px 1.5px at 250px 200px, #C4B5FD 98%, transparent);
    background-size: 300px 300px, 350px 350px, 250px 250px;
    animation: sparkleDrift 18s linear infinite;
}

.stApp:has(.overview-hero) [data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 10% 10%, rgba(37, 99, 235, 0.12), transparent 40%),
        radial-gradient(ellipse at 90% 80%, rgba(124, 58, 237, 0.13), transparent 40%);
}

/* Hero banner */
.overview-hero {
    padding: 32px;
    border-radius: 22px;
    margin-bottom: 25px;
    background: linear-gradient(
        120deg,
        rgba(15, 23, 42, 0.96),
        rgba(30, 41, 90, 0.90),
        rgba(76, 29, 149, 0.65)
    );
    border: 1px solid rgba(125, 211, 252, 0.25);
    animation: glowPulse 5s ease-in-out infinite;
}

.overview-hero h1 {
    color: #FFFFFF !important;
    font-size: 35px;
    margin: 0 0 10px 0;
    letter-spacing: 1px;
}

.overview-hero p {
    color: #CBD5E1 !important;
    font-size: 15px;
    margin: 0;
}

.overview-tag {
    display: inline-block;
    padding: 6px 13px;
    margin-bottom: 15px;
    border-radius: 30px;
    background: rgba(56, 189, 248, 0.15);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #7DD3FC !important;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
}

/* Workspace cards */
.overview-card {
    min-height: 145px;
    padding: 21px;
    border-radius: 17px;
    background: linear-gradient(
        145deg,
        rgba(30, 41, 59, 0.92),
        rgba(15, 23, 42, 0.95)
    );
    border: 1px solid rgba(96, 165, 250, 0.25);
    transition: all 0.3s ease;
}

.overview-card:hover {
    transform: translateY(-6px);
    border-color: #38BDF8;
    box-shadow: 0 10px 30px rgba(56, 189, 248, 0.16);
}

.overview-card h3 {
    color: #7DD3FC !important;
    font-size: 17px;
    margin-bottom: 12px;
}

.overview-card p {
    color: #CBD5E1 !important;
    font-size: 13px;
    line-height: 1.7;
}

.overview-section-title {
    color: #F8FAFC !important;
    font-size: 21px;
    font-weight: 700;
    margin: 25px 0 15px 0;
}

/* Metric cards */
.stApp:has(.overview-hero) [data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.72);
    padding: 17px;
    border: 1px solid rgba(96, 165, 250, 0.20);
    border-radius: 15px;
    animation: floatCard 6s ease-in-out infinite;
}

.stApp:has(.overview-hero) [data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

.stApp:has(.overview-hero) [data-testid="stMetricValue"] {
    color: #7DD3FC !important;
}

/* Respect reduced-motion preferences */
@media (prefers-reduced-motion: reduce) {
    .stApp:has(.overview-hero)::before,
    .overview-hero,
    .stApp:has(.overview-hero) [data-testid="stMetric"] {
        animation: none !important;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SAMPLE DATA
# =========================================================

@st.cache_data
def create_sample_data():
    X, y = make_classification(
        n_samples=700,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_repeated=0,
        n_classes=2,
        weights=[0.58, 0.42],
        class_sep=1.0,
        random_state=42
    )

    df = pd.DataFrame(
        X,
        columns=[
            "annual_income",
            "credit_score",
            "loan_amount",
            "employment_years",
            "debt_ratio",
            "account_balance"
        ]
    )

    df["employment_type"] = np.random.default_rng(42).choice(
        ["Salaried", "Self-employed", "Contract"],
        size=len(df)
    )

    df["region"] = np.random.default_rng(7).choice(
        ["North", "South", "East", "West"],
        size=len(df)
    )

    df["Outcome"] = y
    return df


# =========================================================
# SESSION STATE
# =========================================================

if "data" not in st.session_state:
    st.session_state.data = create_sample_data()

if "results" not in st.session_state:
    st.session_state.results = None

if "data_source" not in st.session_state:
    st.session_state.data_source = "Sample dataset"

if "target_column" not in st.session_state:
    st.session_state.target_column = "Outcome"


def clear_results():
    st.session_state.results = None


# =========================================================
# MODEL TRAINING
# =========================================================

def train_models(data, target_column, test_size=0.2):
    if target_column not in data.columns:
        raise ValueError("The selected target column is not in the dataset.")

    if data[target_column].nunique(dropna=True) < 2:
        raise ValueError("The target column must contain at least two classes.")

    working_data = data.dropna(subset=[target_column]).copy()

    X = working_data.drop(columns=[target_column])
    y = working_data[target_column]

    if X.shape[1] == 0:
        raise ValueError("Your dataset must contain at least one feature column.")

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("num", numeric_transformer, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("cat", categorical_transformer, categorical_features)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    # Stratify only when every class has enough rows.
    class_counts = y.value_counts()
    stratify_value = y if class_counts.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify_value
    )

    model_definitions = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500,
            random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        )
    }

    trained_models = {}
    metric_rows = []

    for model_name, estimator in model_definitions.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        average_type = "binary" if y.nunique() == 2 else "weighted"

        metrics = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions,
                average=average_type,
                zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions,
                average=average_type,
                zero_division=0
            ),
            "F1-score": f1_score(
                y_test, predictions,
                average=average_type,
                zero_division=0
            )
        }

        trained_models[model_name] = {
            "pipeline": pipeline,
            "predictions": predictions,
            "metrics": metrics
        }

        metric_rows.append({
            "Model": model_name,
            **metrics
        })

    return {
        "models": trained_models,
        "X_test": X_test,
        "y_test": y_test,
        "X_train": X_train,
        "y_train": y_train,
        "target": target_column,
        "features": X.columns.tolist(),
        "comparison": pd.DataFrame(metric_rows)
    }


# =========================================================
# SHAP HELPERS
# =========================================================

def to_dense_array(values):
    """Convert sparse matrices to dense arrays for SHAP."""
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values)


def create_shap_explanation(pipeline, raw_background, raw_examples):
    """
    Explain the fitted estimator after applying the pipeline's
    preprocessing steps. Returns SHAP values and transformed names.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    background = to_dense_array(preprocessor.transform(raw_background))
    examples = to_dense_array(preprocessor.transform(raw_examples))

    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        feature_names = [f"Feature {i + 1}" for i in range(examples.shape[1])]

    # Keep the background small to reduce memory and runtime.
    background = background[:40]
    examples = examples[:12]

    if isinstance(estimator, (DecisionTreeClassifier, RandomForestClassifier)):
        explainer = shap.TreeExplainer(estimator, data=background)
        shap_values = explainer(examples, check_additivity=False)
    else:
        explainer = shap.LinearExplainer(estimator, background)
        shap_values = explainer(examples)

    return shap_values, feature_names, examples


def shap_importance_dataframe(shap_values, feature_names):
    values = np.asarray(shap_values.values)

    # Multi-class SHAP commonly has shape:
    # samples x features x classes.
    if values.ndim == 3:
        importance = np.abs(values).mean(axis=(0, 2))
    elif values.ndim == 2:
        importance = np.abs(values).mean(axis=0)
    else:
        raise ValueError("Unexpected SHAP output shape.")

    return (
        pd.DataFrame({
            "Feature": feature_names,
            "Mean |SHAP value|": importance
        })
        .sort_values("Mean |SHAP value|", ascending=False)
    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("""
        <div style="padding: 12px 0 25px 0;">
            <div class="brand">
                MODELI<span class="brand-accent">Q</span>
            </div>
            <div class="tagline">
                ML MODEL RELIABILITY WORKBENCH
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("### NAVIGATION")

    pages = [
        "Overview",
        "Dataset Explorer",
        "Model Training",
        "Performance Evaluation",
        "Explainability",
        "Prediction Lab",
        "Reports"
    ]

    selected_page = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.caption("MODELIQ • Model Intelligence Workspace")


# =========================================================
# OVERVIEW
# =========================================================


if selected_page == "Overview":

    # Premium Hero Banner
    st.markdown("""
    <div class="overview-hero">
        <div class="overview-tag">✦ INTELLIGENT ML WORKSPACE</div>
        <h1>Welcome to MODELIQ ✨</h1>
        <p>
            Explore your data. Train intelligent models.
            Understand every prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    data = st.session_state.data

    # Dashboard Metrics
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Rows", f"{data.shape[0]:,}")
    c2.metric("Dataset Columns", f"{data.shape[1]:,}")

    c3.metric(
        "Models Trained",
        len(st.session_state.results["models"])
        if st.session_state.results else 0
    )

    c4.metric(
        "Missing Values",
        int(data.isna().sum().sum())
    )

    # Workspace Overview
    st.markdown(
        '<div class="overview-section-title">✦ Your ML Workspace</div>',
        unsafe_allow_html=True
    )

    card1, card2, card3 = st.columns(3)

    with card1:
        st.markdown("""
        <div class="overview-card">
            <h3>📊 Dataset Explorer</h3>
            <p>
                Discover patterns, inspect data quality
                and understand your dataset.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with card2:
        st.markdown("""
        <div class="overview-card">
            <h3>🧠 Model Training</h3>
            <p>
                Train machine learning models and
                compare their predictive performance.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with card3:
        st.markdown("""
        <div class="overview-card">
            <h3>🔍 Explainability</h3>
            <p>
                Explore feature importance and SHAP
                explanations behind model predictions.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Latest Model Comparison
    if st.session_state.results:

        st.markdown(
            '<div class="overview-section-title">✦ Latest Model Comparison</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            st.session_state.results["comparison"],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "Upload or use a dataset, then train models "
            "to begin your analysis."
        )


# =========================================================
# DATASET EXPLORER
# =========================================================

elif selected_page == "Dataset Explorer":

    st.markdown(
        '<div class="main-title">Dataset Explorer</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Upload, preview and inspect your dataset.</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload a CSV dataset",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)
            st.session_state.data = uploaded_data
            st.session_state.data_source = uploaded_file.name
            st.session_state.target_column = (
                uploaded_data.columns[-1]
            )
            clear_results()
            st.success(f"Loaded dataset: {uploaded_file.name}")
        except Exception as error:
            st.error(f"Unable to read this CSV file: {error}")

    data = st.session_state.data

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{data.shape[0]:,}")
    c2.metric("Columns", data.shape[1])
    c3.metric("Missing Values", int(data.isna().sum().sum()))

    st.markdown("### Data Preview")
    st.dataframe(data.head(30), use_container_width=True)

    st.markdown("### Column Information")
    info_df = pd.DataFrame({
        "Column": data.columns,
        "Data Type": [str(dtype) for dtype in data.dtypes],
        "Missing Values": data.isna().sum().values,
        "Unique Values": data.nunique(dropna=True).values
    })
    st.dataframe(info_df, use_container_width=True, hide_index=True)

    st.markdown("### Statistical Summary")
    st.dataframe(
        data.describe(include="all").transpose(),
        use_container_width=True
    )


# =========================================================
# MODEL TRAINING
# =========================================================

elif selected_page == "Model Training":

    st.markdown(
        '<div class="main-title">Model Training Studio</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Train multiple classification models '
        'using a consistent preprocessing workflow.</div>',
        unsafe_allow_html=True
    )

    data = st.session_state.data

    target_default = (
        data.columns.get_loc(st.session_state.target_column)
        if st.session_state.target_column in data.columns
        else len(data.columns) - 1
    )

    target_column = st.selectbox(
        "Select target column",
        data.columns.tolist(),
        index=target_default,
        key="training_target_selector"
    )

    test_size_percent = st.slider(
        "Test data percentage",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    st.caption(
        "MODELIQ currently trains Logistic Regression, Decision Tree "
        "and Random Forest classifiers."
    )

    if st.button("Train Models", type="primary"):
        try:
            with st.spinner("Training models. Please wait..."):
                st.session_state.results = train_models(
                    data,
                    target_column,
                    test_size=test_size_percent / 100
                )
                st.session_state.target_column = target_column

            st.success("All three models were trained successfully!")

        except Exception as error:
            st.session_state.results = None
            st.error(f"Model training failed: {error}")

    if st.session_state.results:
        st.markdown("### Training Results")
        st.dataframe(
            st.session_state.results["comparison"],
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# PERFORMANCE EVALUATION
# =========================================================

elif selected_page == "Performance Evaluation":

    st.markdown(
        '<div class="main-title">Performance Evaluation</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Evaluate model performance using '
        'classification metrics and confusion matrices.</div>',
        unsafe_allow_html=True
    )

    if st.session_state.results is None:
        st.warning("Train your models before viewing performance.")
    else:
        results = st.session_state.results

        selected_model = st.selectbox(
            "Choose model",
            list(results["models"].keys()),
            key="evaluation_model"
        )

        model_result = results["models"][selected_model]
        metrics = model_result["metrics"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['Accuracy']:.3f}")
        m2.metric("Precision", f"{metrics['Precision']:.3f}")
        m3.metric("Recall", f"{metrics['Recall']:.3f}")
        m4.metric("F1-score", f"{metrics['F1-score']:.3f}")

        y_test = results["y_test"]
        predictions = model_result["predictions"]
        labels = sorted(pd.Series(y_test).unique().tolist(), key=str)

        cm = confusion_matrix(y_test, predictions, labels=labels)

        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=[str(label) for label in labels],
            y=[str(label) for label in labels],
            labels={
                "x": "Predicted Label",
                "y": "Actual Label",
                "color": "Count"
            },
            title="Confusion Matrix",
            color_continuous_scale="Blues",
            template="plotly_dark"
        )
        fig_cm.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#FFFFFF", size=14),
    title_font=dict(color="#FFFFFF", size=20),
    xaxis=dict(
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12),
        gridcolor="#475569"
    ),
    yaxis=dict(
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12),
        gridcolor="#475569"
    ),
    coloraxis_colorbar=dict(
        tickfont=dict(color="#FFFFFF"),
        title_font=dict(color="#FFFFFF")
    )
)
        st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("### Classification Report")
        report = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)

        st.markdown("### Model Comparison")
        comparison = results["comparison"].melt(
            id_vars="Model",
            var_name="Metric",
            value_name="Score"
        )
        fig_compare = px.bar(
            comparison,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            template="plotly_dark",
            title="Comparison Across Models"
        )
        fig_compare.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#FFFFFF", size=14),
    title_font=dict(color="#FFFFFF", size=20),
    xaxis=dict(
        title_font=dict(color="#FFFFFF"),
        tickfont=dict(color="#FFFFFF"),
        gridcolor="#475569"
    ),
    yaxis=dict(
        title_font=dict(color="#FFFFFF"),
        tickfont=dict(color="#FFFFFF"),
        gridcolor="#475569",
        range=[0, 1]
    ),
    legend=dict(
        font=dict(color="#FFFFFF")
    )
)
        st.plotly_chart(fig_compare, use_container_width=True)


# =========================================================
# EXPLAINABILITY
# =========================================================

elif selected_page == "Explainability":

    st.markdown(
        '<div class="main-title">Explainable AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Understand which features influence '
        'model decisions using feature importance and SHAP.</div>',
        unsafe_allow_html=True
    )

    if st.session_state.results is None:
        st.warning("Train your models before exploring explainability.")
    else:
        results = st.session_state.results
        models = results["models"]

        selected_model = st.selectbox(
            "Choose model for explanation",
            list(models.keys()),
            key="explainability_model"
        )

        pipeline = models[selected_model]["pipeline"]
        estimator = pipeline.named_steps["model"]
        preprocessor = pipeline.named_steps["preprocessor"]

        st.markdown("### Traditional Feature Importance")

        try:
            feature_names = preprocessor.get_feature_names_out()

            if hasattr(estimator, "feature_importances_"):
                importance = estimator.feature_importances_
            elif hasattr(estimator, "coef_"):
                importance = np.abs(estimator.coef_)
                if importance.ndim > 1:
                    importance = importance.mean(axis=0)
            else:
                importance = None

            if importance is not None:
                importance_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importance
                }).sort_values(
                    "Importance",
                    ascending=False
                ).head(15)

                fig = px.bar(
                    importance_df.sort_values("Importance"),
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Blues",
                    template="plotly_dark",
                    title="Top Feature Importance"
                )
                fig.update_layout(
    height=500,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#FFFFFF", size=14),
    title_font=dict(color="#38BDF8", size=20),
    xaxis=dict(
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12),
        gridcolor="#475569"
    ),
    yaxis=dict(
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12),
        gridcolor="#475569",
        automargin=True
    )
)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(
                    importance_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("Traditional feature importance is unavailable for this model.")

        except Exception as error:
            st.warning(f"Traditional feature importance unavailable: {error}")

        st.markdown("---")
        st.markdown("### SHAP Explainability")
        st.caption(
            "SHAP estimates how each transformed feature contributes to "
            "the model output. These values describe model behaviour, "
            "not causation."
        )

        if st.button("Generate SHAP Explanation", type="primary"):
            try:
                X_test = results["X_test"]

                if len(X_test) < 2:
                    st.warning("There are not enough test rows for SHAP.")
                else:
                    with st.spinner("Calculating SHAP values..."):
                        background = X_test.iloc[
                            :min(40, len(X_test))
                        ].copy()

                        examples = X_test.iloc[
                            :min(12, len(X_test))
                        ].copy()

                        shap_values, shap_feature_names, transformed_examples = (
                            create_shap_explanation(
                                pipeline,
                                background,
                                examples
                            )
                        )

                        shap_df = shap_importance_dataframe(
                            shap_values,
                            shap_feature_names
                        )

                    st.success("SHAP explanation generated successfully!")

                    st.markdown("#### Global SHAP Feature Importance")

                    fig_shap = px.bar(
                        shap_df.head(15).sort_values("Mean |SHAP value|"),
                        x="Mean |SHAP value|",
                        y="Feature",
                        orientation="h",
                        color="Mean |SHAP value|",
                        color_continuous_scale="Blues",
                        template="plotly_dark",
                        title="Global SHAP Importance"
                    )
                    fig_shap.update_layout(
    height=500,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#FFFFFF", size=14),
    title_font=dict(color="#38BDF8", size=20),
    xaxis=dict(
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12),
        gridcolor="#475569"
    ),
    yaxis=dict(
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12),
        gridcolor="#475569",
        automargin=True
    )
)
                    st.plotly_chart(fig_shap, use_container_width=True)

                    st.dataframe(
                        shap_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.markdown("#### Individual Prediction Explanation")

                    selected_row = st.selectbox(
                        "Select test record",
                        list(range(len(examples))),
                        format_func=lambda value: f"Test record {value + 1}",
                        key="shap_record_selector"
                    )

                    values = np.asarray(shap_values.values)
                    row_values = values[selected_row]

                    # For multi-class outputs, show the class with
                    # the largest absolute contribution sum.
                    if row_values.ndim == 2:
                        class_index = int(
                            np.abs(row_values).sum(axis=0).argmax()
                        )
                        row_values = row_values[:, class_index]

                    local_df = pd.DataFrame({
                        "Feature": shap_feature_names,
                        "SHAP contribution": row_values
                    })
                    local_df["Direction"] = np.where(
                        local_df["SHAP contribution"] >= 0,
                        "Positive contribution",
                        "Negative contribution"
                    )
                    local_df["Absolute contribution"] = (
                        local_df["SHAP contribution"].abs()
                    )
                    local_df = local_df.sort_values(
                        "Absolute contribution",
                        ascending=False
                    ).head(15)

                    fig_local = px.bar(
                        local_df.sort_values("SHAP contribution"),
                        x="SHAP contribution",
                        y="Feature",
                        orientation="h",
                        color="SHAP contribution",
                        color_continuous_scale="RdBu",
                        color_continuous_midpoint=0,
                        template="plotly_dark",
                        title=f"SHAP Contributions — Test Record {selected_row + 1}"
                    )
                    fig_local.update_layout(
    height=500,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#FFFFFF", size=14),
    title_font=dict(color="#38BDF8", size=20),
    xaxis=dict(
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12),
        gridcolor="#475569",
        zerolinecolor="#FFFFFF"
    ),
    yaxis=dict(
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12),
        gridcolor="#475569",
        automargin=True
    )
)
                    st.plotly_chart(fig_local, use_container_width=True)

                    st.dataframe(
                        local_df[
                            ["Feature", "SHAP contribution", "Direction"]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

            except Exception as error:
                st.error(
                    "SHAP could not generate an explanation for this model. "
                    f"Technical details: {error}"
                )

        else:
            st.info(
                "Select a model and click 'Generate SHAP Explanation' "
                "to calculate global and individual explanations."
            )


# =========================================================
# PREDICTION LAB
# =========================================================

elif selected_page == "Prediction Lab":

    st.markdown(
        '<div class="main-title">Prediction Lab</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Explore predictions made by your trained models.</div>',
        unsafe_allow_html=True
    )

    if st.session_state.results is None:
        st.warning("Train your models before using the Prediction Lab.")
    else:
        results = st.session_state.results

        selected_model = st.selectbox(
            "Choose prediction model",
            list(results["models"].keys()),
            key="prediction_model"
        )

        X_test = results["X_test"]
        pipeline = results["models"][selected_model]["pipeline"]

        if len(X_test) > 0:
            row_index = st.number_input(
                "Test record number",
                min_value=1,
                max_value=len(X_test),
                value=1,
                step=1
            )

            input_row = X_test.iloc[[int(row_index) - 1]]

            st.markdown("### Input Features")
            st.dataframe(input_row, use_container_width=True)

            if st.button("Generate Prediction", type="primary"):
                prediction = pipeline.predict(input_row)[0]

                st.markdown("### Prediction Result")
                st.success(f"Predicted class: {prediction}")

                if hasattr(pipeline, "predict_proba"):
                    probabilities = pipeline.predict_proba(input_row)[0]
                    classes = pipeline.named_steps["model"].classes_

                    probability_df = pd.DataFrame({
                        "Class": [str(value) for value in classes],
                        "Probability": probabilities
                    })

                    fig_probability = px.bar(
                        probability_df,
                        x="Class",
                        y="Probability",
                        color="Probability",
                        color_continuous_scale="Blues",
                        template="plotly_dark",
                        title="Prediction Probabilities"
                    )
                    fig_probability.update_layout(
                        height=450,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#FFFFFF", size=14),
                        title_font=dict(color="#38BDF8", size=20),
                        xaxis=dict(
                            title_font=dict(color="#FFFFFF", size=14),
                            tickfont=dict(color="#FFFFFF", size=13),
                            gridcolor="#475569"
                        ),
                        yaxis=dict(
                            title_font=dict(color="#FFFFFF", size=14),
                            tickfont=dict(color="#FFFFFF", size=13),
                            gridcolor="#475569",
                            range=[0, 1]
                        ),
                        legend=dict(
                            font=dict(color="#FFFFFF")
                        ),
                        coloraxis_colorbar=dict(
                            tickfont=dict(color="#FFFFFF"),
                            title_font=dict(color="#FFFFFF")
                        )
                    )
                    st.plotly_chart(
                        fig_probability,
                        use_container_width=True
                    )

                    st.caption(
                        "Probabilities are model estimates, not guarantees "
                        "that a prediction is correct."
                    )


# =========================================================
# REPORTS
# =========================================================

elif selected_page == "Reports":

    st.markdown(
        '<div class="main-title">Reports Center</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Review and export your model evaluation results.</div>',
        unsafe_allow_html=True
    )

    if st.session_state.results is None:
        st.warning("Train your models before generating reports.")
    else:
        results = st.session_state.results

        st.markdown("### Model Evaluation Summary")
        st.dataframe(
            results["comparison"],
            use_container_width=True,
            hide_index=True
        )

        csv_data = results["comparison"].to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Model Metrics (CSV)",
            data=csv_data,
            file_name="modeliq_model_metrics.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("### Test Dataset Predictions")

        prediction_rows = []
        for model_name, model_result in results["models"].items():
            for actual, predicted in zip(
                results["y_test"],
                model_result["predictions"]
            ):
                prediction_rows.append({
                    "Model": model_name,
                    "Actual": actual,
                    "Predicted": predicted,
                    "Correct": actual == predicted
                })

        predictions_df = pd.DataFrame(prediction_rows)

        st.dataframe(
            predictions_df.head(50),
            use_container_width=True,
            hide_index=True
        )

        predictions_csv = predictions_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Prediction Details (CSV)",
            data=predictions_csv,
            file_name="modeliq_prediction_details.csv",
            mime="text/csv",
            use_container_width=True
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")
st.markdown(
    '<div style="text-align:center; color:#8295AD; font-size:12px;">'
    'MODELIQ • Your ML Model Reliability & Explainability Workbench'
    '</div>',
    unsafe_allow_html=True
)
