"""Streamlit front end. No visitor inputs are written to disk."""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from profiles import FIELDS, NAMES
from report import band, explain, make_pdf

st.set_page_config(page_title="Health Risk Analyzer", page_icon="🩺", layout="wide")
ROOT = Path(__file__).resolve().parent / "models"
REPO = "https://github.com/ramanayakarwa/Health-Risk-Analyzer-"
PAGES = ["🏠 Home", "❤️ Heart Disease Prediction", "🩸 Diabetes Prediction", "🧠 Stroke Prediction",
         "📊 Model Performance Dashboard", "📈 Feature Importance and ROC Curves",
         "📄 Download PDF Report", "ℹ️ About Project"]
RESULTS = st.session_state.setdefault("results", {})
SAVED = st.session_state.setdefault("examples", {})
METRICS = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "precision": "Precision",
           "recall": "Recall", "f1": "F1", "roc_auc": "ROC AUC", "average_precision": "Average precision"}


def summary(key):
    return json.loads((ROOT / f"{key}_summary.json").read_text(encoding="utf8"))


@st.cache_resource
def load_model(key, modified):
    return joblib.load(ROOT / f"{key}_rf_model.pkl")


def navigate(page):
    st.session_state.page = page


def clear(key):
    RESULTS.pop(key, None)
    SAVED.pop(key, None)
    for col in FIELDS[key]:
        st.session_state.pop(f"{key}_{col}", None)


def home():
    st.title("Health Risk Analyzer")
    st.write("Try a fictional case, inspect the model’s errors and export a summary of your examples.")
    for i, (column, key) in enumerate(zip(st.columns(3), NAMES), 1):
        with column.container(border=True):
            st.subheader(PAGES[i].split()[0] + " " + NAMES[key])
            st.write({"heart": "Explore exercise, ECG and blood test features.",
                      "diabetes": "Explore the relationship between lab values and the model score.",
                      "stroke": "Explore medical history and lifestyle features."}[key])
            st.caption(f"{len(FIELDS[key])} inputs · {summary(key)['test_size']:,} test cases")
            st.button("Try example", key="try_"+key, on_click=navigate, args=(PAGES[i],), width="stretch")
    with st.container(border=True):
        st.subheader("Why look beyond accuracy?")
        m = summary("stroke")
        (tn, fp), (fn, tp) = m["confusion"]
        st.write(f"The stroke model identified {tp} of {tp+fn} positive test cases. It also flagged {fp} of "
                 f"{tn+fp} negative cases. Use the dashboard to compare these trade-offs across models.")
        st.button("Compare models", on_click=navigate, args=(PAGES[4],), type="primary")


def prediction(key):
    st.title(NAMES[key] + " prediction")
    st.caption("Edit the fictional example. Values and codes use this model’s dataset scale.")
    left, right = st.columns([2, 1])
    with left.container(border=True):
        values = {}
        cols = st.columns(2)
        for i, (name, (label, default, limits)) in enumerate(FIELDS[key].items()):
            default = SAVED.get(key, {}).get(name, default)
            widget = f"{key}_{name}"
            with cols[i % 2]:
                if isinstance(limits, dict):
                    options = list(limits)
                    values[name] = st.selectbox(label, options, index=options.index(default),
                                                format_func=limits.get, key=widget)
                else:
                    step = 1 if isinstance(default, int) else 0.01
                    values[name] = st.number_input(label, *limits, value=default, step=step, key=widget)
        a, b = st.columns(2)
        submit = a.button("Run prediction", type="primary", width="stretch")
        b.button("Reset example", on_click=clear, args=(key,), width="stretch")
    if values != SAVED.get(key):
        RESULTS.pop(key, None)
    SAVED[key] = values
    if submit:
        model = load_model(key, (ROOT / f"{key}_rf_model.pkl").stat().st_mtime_ns)
        RESULTS[key] = float(model.predict_proba(pd.DataFrame([values]))[0, 1])
    with right.container(border=True):
        st.subheader("Model output")
        if key in RESULTS:
            score = RESULTS[key]
            st.metric("Class 1 score", f"{score:.2%}")
            st.progress(score)
            color = {"Low": "green", "Moderate": "orange", "High": "red"}[band(score)]
            st.badge(band(score) + " score", color=color)
            st.write(explain(score))
            st.button("View report", on_click=navigate, args=(PAGES[6],))
        else:
            st.write("Run the model to see the score for these inputs.")
        with st.expander("General health tips"):
            st.markdown("Explore [physical activity](https://www.who.int/news-room/fact-sheets/detail/physical-activity) "
                        "and [varied meals](https://www.who.int/news-room/fact-sheets/detail/healthy-diet) "
                        "in the WHO guides. These resources are independent of the model score.")
        st.caption("Low < 30% · Moderate 30% to < 70% · High ≥ 70%. These are display bands, not clinical criteria.")
        st.caption("The score is the forest’s average class 1 output. It is not a personal probability of illness.")


def choose():
    return st.selectbox("Explore model", list(NAMES), format_func=NAMES.get)


def dashboard():
    st.title("Model performance")
    st.write("Each model was evaluated on a separate, untouched 20% test split. The datasets have different class distributions.")
    data = {k: summary(k) for k in NAMES}
    table = pd.DataFrame({NAMES[k]: {label: f"{m[field]:.2%}" for field, label in METRICS.items()}
                          for k, m in data.items()})
    st.table(table)
    key = choose()
    m = data[key]
    a, b, c = st.columns(3)
    a.metric("Training rows", m["train_size"])
    b.metric("Test rows", m["test_size"])
    c.metric("Positive test cases", m["positives"])
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(m["confusion"], index=["Actual negative", "Actual positive"],
                          columns=["Predicted negative", "Predicted positive"]))
    st.caption("Scores above 50% predict class 1. Recall measures how many positive cases were found. "
               "Precision measures how often positive predictions were correct.")
    st.button("Explore charts", on_click=navigate, args=(PAGES[5],))


def charts():
    st.title("Feature importance and ROC curves")
    key = choose()
    df = pd.read_csv(ROOT / f"{key}_feature_importance.csv")
    df["Feature"] = df.Feature.map(lambda x: FIELDS[key][x][0])
    bars = alt.Chart(df).mark_bar(color="#00776B").encode(
        x=alt.X("Importance:Q", title="Mean decrease in ROC AUC"), y=alt.Y("Feature:N", sort="-x", title=None),
        tooltip=["Feature", alt.Tooltip("Importance", format=".4f"), alt.Tooltip("Std", format=".4f")])
    st.altair_chart(bars.properties(height=345), width="stretch")
    st.caption("Each feature was shuffled five times on the test set. Negative values indicate that shuffling improved "
               "the measured score. Importance describes the model, not causation.")
    st.subheader("ROC comparison")
    rows = []
    for k in NAMES:
        m = summary(k)
        for i, (x, y) in enumerate(zip(m["fpr"], m["tpr"])):
            rows.append(dict(x=x, y=y, point=i, model=f"{NAMES[k]} ({m['roc_auc']:.3f})"))
    base = alt.Chart(pd.DataFrame(rows)).mark_line(strokeWidth=3).encode(
        x=alt.X("x:Q", title="False positive rate"), y=alt.Y("y:Q", title="True positive rate"),
        order="point:Q", color=alt.Color("model:N", title="Model (AUC)", legend=alt.Legend(orient="bottom", columns=1)))
    line = alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(strokeDash=[5, 5], color="gray").encode(x="x:Q", y="x:Q")
    st.altair_chart((line + base).properties(height=330), width="stretch")
    st.caption("Each curve shows the effect of changing the threshold. The dashed diagonal represents chance ranking.")


def reports():
    st.title("Download PDF report")
    if not RESULTS:
        st.info("Run at least one prediction. Only results from this session will appear here.")
        st.button("Choose a model", on_click=navigate, args=(PAGES[0],))
        return
    for key, score in RESULTS.items():
        st.write(f"**{NAMES[key]}** · {score:.2%} · {band(score)} score")
    st.download_button("Download PDF", make_pdf(RESULTS), "Health_Report.pdf", "application/pdf", type="primary")
    st.caption("The report includes scores and interpretation notes, without the original inputs.")
    if st.button("Clear all examples"):
        for key in NAMES:
            clear(key)
        st.rerun()


def about():
    st.title("About the project")
    st.write("A third-year Computer and Communication Engineering mini-project at K. J. Somaiya College of Engineering.")
    st.write("**Project team** · Kavyanjali Kadam and Ramanaya Karwa")
    st.subheader("How the models were built")
    st.write("Three random forests learn from the Cleveland heart, diabetes and stroke datasets. "
             "We reserve a stratified test set before fitting preprocessing and use SMOTENC inside "
             "three-fold cross-validation. GridSearchCV selects the model by average precision.")
    st.write("The datasets describe recorded labels, without a shared future time horizon. "
             "External validation and calibration would be needed to assess generalization.")
    st.link_button("Open GitHub repository", REPO)


st.sidebar.title("Health Risk Analyzer")
page = st.sidebar.radio("Navigation", PAGES, key="page")
status = st.sidebar.empty()
st.info("Educational demo • Use fictional inputs only. These models are not clinically validated and cannot diagnose illness.")
if page in PAGES[1:4]:
    prediction(list(NAMES)[PAGES.index(page)-1])
else:
    {PAGES[0]: home, PAGES[4]: dashboard, PAGES[5]: charts, PAGES[6]: reports, PAGES[7]: about}[page]()
status.caption(f"{len(RESULTS)} of 3 examples scored · Session only")
