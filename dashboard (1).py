"""Streamlit dashboard: 30-day hospital readmission (ITEC 3040, Group F).

Needs these files in the same folder:
  - diabetic_data.csv   (if missing, it is downloaded with kagglehub)
  - preprocessor.pkl, xgboost_model.pkl, threshold.pkl   (saved by the notebook)

Run with:  streamlit run dashboard.py

The data preparation below repeats sections 2-4 of the notebook exactly (same cleaning,
same features, same patient split with random_state=42), so every number on the
dashboard is computed on the same test set as the report. Nothing here retrains XGBoost:
it uses the saved model. The baseline and decision tree are rebuilt the same way as in
the notebook (they take a few seconds and are not saved as files).
"""

import os

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from scipy.sparse import vstack
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#8c8c8c", "#666666"
MODEL_COLORS = {"XGBoost": BLUE, "Decision tree": ORANGE, "Baseline": GREY}

DISCHARGE_GROUPS = {1: "Home", 6: "Home with services", 8: "Home with services",
                    3: "Nursing facility", 4: "Nursing facility", 15: "Nursing facility",
                    23: "Nursing facility", 24: "Nursing facility", 22: "Rehab",
                    7: "Left against advice", 13: "Hospice", 14: "Hospice",
                    18: "Unknown", 25: "Unknown", 26: "Unknown"}
ADMISSION_TYPE_GROUPS = {1: "Emergency", 2: "Urgent", 3: "Elective", 5: "Unknown", 6: "Unknown", 8: "Unknown"}
ADMISSION_SOURCE_GROUPS = {7: "Emergency room", 1: "Referral", 2: "Referral", 3: "Referral",
                           4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer", 18: "Transfer",
                           22: "Transfer", 25: "Transfer", 26: "Transfer",
                           9: "Unknown", 15: "Unknown", 17: "Unknown", 20: "Unknown", 21: "Unknown"}

PLAIN_NAMES = {
    "number_inpatient": "Prior inpatient visits", "number_emergency": "Prior emergency visits",
    "number_outpatient": "Prior outpatient visits", "discharge_disposition_id": "Discharge destination",
    "admission_type_id": "Admission type", "admission_source_id": "Admission source",
    "time_in_hospital": "Days in hospital", "num_lab_procedures": "Lab procedures",
    "num_procedures": "Other procedures", "num_medications": "Number of medications",
    "number_diagnoses": "Number of diagnoses", "medical_specialty": "Medical specialty",
    "diag_1": "Primary diagnosis", "diag_2": "Secondary diagnosis", "diag_3": "Third diagnosis",
    "max_glu_serum": "Max glucose test", "A1Cresult": "A1C test", "diabetesMed": "On diabetes medication",
    "change": "Diabetes medication changed", "insulin_given": "Insulin given",
    "insulin_changed": "Insulin dose changed", "age": "Age group",
}


def diag_group(code):
    if code == "Unknown":
        return "Missing"
    if code.startswith(("V", "E")):
        return "Other"
    n = int(float(code))
    if 390 <= n <= 459 or n == 785:
        return "Circulatory"
    if 460 <= n <= 519 or n == 786:
        return "Respiratory"
    if 520 <= n <= 579 or n == 787:
        return "Digestive"
    if n == 250:
        return "Diabetes"
    if 800 <= n <= 999:
        return "Injury"
    if 710 <= n <= 739:
        return "Musculoskeletal"
    if 580 <= n <= 629 or n == 788:
        return "Genitourinary"
    if 140 <= n <= 239:
        return "Neoplasms"
    return "Other"


# ---------------------------------------------------------------- data and models

@st.cache_data(show_spinner="Preparing the data...")
def prepare_data():
    """Sections 2-4 of the notebook: clean, engineer features, split by patient."""
    csv_path = os.path.join(ROOT, "diabetic_data.csv")
    if not os.path.exists(csv_path):
        import kagglehub
        csv_path = os.path.join(kagglehub.dataset_download("brandao/diabetes"), "diabetic_data.csv")
    df = pd.read_csv(csv_path, na_values="?", keep_default_na=False, low_memory=False)

    df["readmitted_30"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["weight"])

    meds = list(df.loc[:, "metformin":"metformin-pioglitazone"].columns)
    share = (df[meds] != "No").mean() * 100
    rare_drugs = share[share < 1].index.tolist()

    df["payer_code"] = df["payer_code"].fillna("Unknown")
    df["medical_specialty"] = df["medical_specialty"].fillna("Unknown")
    df["gender"] = df["gender"].replace("Unknown/Invalid", "Unknown")
    df["race"] = df["race"].fillna("Unknown")
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].fillna("Unknown")

    df = df[~df["discharge_disposition_id"].isin([11, 19, 20, 21])]
    df["discharge_disposition_id"] = df["discharge_disposition_id"].map(DISCHARGE_GROUPS).fillna("Other facility")
    df["admission_type_id"] = df["admission_type_id"].map(ADMISSION_TYPE_GROUPS).fillna("Other")
    df["admission_source_id"] = df["admission_source_id"].map(ADMISSION_SOURCE_GROUPS).fillna("Other")
    df["age"] = df["age"].replace({"[0-10)": "[0-20)", "[10-20)": "[0-20)"})

    df["insulin_given"] = (df["insulin"] != "No").astype(int)
    df["insulin_changed"] = df["insulin"].isin(["Up", "Down"]).astype(int)
    df = df.drop(columns=["insulin"])
    other_drugs = [m for m in meds if m not in rare_drugs and m != "insulin"]
    for drug in other_drugs:
        df[drug + "_given"] = (df[drug] != "No").astype(int)
    df = df.drop(columns=other_drugs)
    df["change"] = (df["change"] == "Ch").astype(int)

    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].apply(diag_group)
    for col in ["number_outpatient", "number_emergency", "number_inpatient"]:
        df[col] = df[col].clip(upper=3)
    df["number_diagnoses"] = df["number_diagnoses"].clip(upper=9)

    y = df["readmitted_30"]
    groups = df["patient_nbr"]
    X = df.drop(columns=["encounter_id", "patient_nbr", "readmitted", "readmitted_30",
                         "race", "payer_code", "gender"] + rare_drugs)

    train_val_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                                   .split(X, y, groups))
    train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                              .split(X.iloc[train_val_idx], y.iloc[train_val_idx], groups.iloc[train_val_idx]))
    train_rows = train_val_idx[train_idx]
    val_rows = train_val_idx[val_idx]

    return df.reset_index(drop=True), X.reset_index(drop=True), y.reset_index(drop=True), train_rows, val_rows, test_idx


@st.cache_resource(show_spinner="Loading the saved model...")
def load_artifacts():
    preprocessor = joblib.load(os.path.join(ROOT, "preprocessor.pkl"))
    model = joblib.load(os.path.join(ROOT, "xgboost_model.pkl"))
    threshold = float(joblib.load(os.path.join(ROOT, "threshold.pkl")))
    return preprocessor, model, threshold


@st.cache_resource(show_spinner="Scoring the test set and rebuilding the comparison models...")
def evaluate():
    df, X, y, train_rows, val_rows, test_rows = prepare_data()
    preprocessor, model, threshold = load_artifacts()

    X_train = preprocessor.transform(X.iloc[train_rows])
    X_val = preprocessor.transform(X.iloc[val_rows])
    X_test = preprocessor.transform(X.iloc[test_rows])
    y_train, y_val, y_test = y.iloc[train_rows], y.iloc[val_rows], y.iloc[test_rows]
    X_train_final = vstack([X_train, X_val])
    y_train_final = pd.concat([y_train, y_val])

    scores = {"XGBoost": model.predict_proba(X_test)[:, 1]}
    thresholds = {"XGBoost": threshold}

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train_final, y_train_final)
    scores["Baseline"] = baseline.predict_proba(X_test)[:, 1]
    thresholds["Baseline"] = None

    # Decision tree: same steps as notebook section 9 (depth and threshold chosen on validation)
    best_depth, best_auc = None, 0
    for depth in [3, 4, 5, 6, 8, 10, 12]:
        dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=50, random_state=42).fit(X_train, y_train)
        auc = roc_auc_score(y_val, dt.predict_proba(X_val)[:, 1])
        if auc > best_auc:
            best_auc, best_depth = auc, depth
    dt = DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=50, random_state=42).fit(X_train, y_train)
    val_scores = dt.predict_proba(X_val)[:, 1]
    best_threshold_dt, best_f1 = None, 0
    for t in np.round(np.arange(0.05, 0.51, 0.01), 2):
        f1 = f1_score(y_val, (val_scores >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_threshold_dt = f1, t
    dt_final = DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=50, random_state=42)
    dt_final.fit(X_train_final, y_train_final)
    scores["Decision tree"] = dt_final.predict_proba(X_test)[:, 1]
    thresholds["Decision tree"] = best_threshold_dt

    # SHAP values for the first 1000 test stays, computed by XGBoost itself (pred_contribs = TreeSHAP)
    contribs = model.get_booster().predict(xgb.DMatrix(X_test[:1000]), pred_contribs=True)[:, :-1]
    numerical = list(preprocessor.transformers_[0][2])
    categorical = list(preprocessor.transformers_[1][2])
    mapping = list(numerical)
    for col, cats in zip(categorical, preprocessor.named_transformers_["cat"].categories_):
        mapping += [col] * len(cats)
    importance = (pd.DataFrame(contribs).T.groupby(mapping).sum().T.abs().mean()
                  .sort_values(ascending=False))

    return {"y_test": y_test.to_numpy(), "scores": scores, "thresholds": thresholds,
            "best_depth": best_depth, "importance": importance,
            "test_info": df.iloc[test_rows][["race", "gender"]].reset_index(drop=True)}


def metrics(y_true, score, threshold):
    pred = (score >= threshold).astype(int) if threshold is not None else (score >= 0.5).astype(int)
    return {
        "Threshold": "—" if threshold is None else f"{threshold:.2f}",
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, score),
        "PR-AUC": average_precision_score(y_true, score),
        "Flagged": int(pred.sum()),
    }


# ---------------------------------------------------------------- chart helpers

def rate_table(data, col, order=None):
    t = data.groupby(col, observed=True)["readmitted_30"].agg(stays="size", rate="mean").reset_index()
    t["rate"] = t["rate"] * 100
    t[col] = t[col].astype(str)
    if order is not None:
        t[col] = pd.Categorical(t[col], categories=[str(o) for o in order], ordered=True)
        t = t.sort_values(col)
    return t


def rate_chart(table, col, label, overall, sort=None, horizontal=False, height=280):
    sort_order = sort if sort is not None else list(table[col].astype(str))
    tooltip = [alt.Tooltip(f"{col}:N", title=label),
               alt.Tooltip("rate:Q", title="Readmitted <30 days (%)", format=".1f"),
               alt.Tooltip("stays:Q", title="Stays", format=",")]
    if horizontal:
        bars = alt.Chart(table).mark_bar(color=BLUE, cornerRadiusEnd=4, height=18).encode(
            y=alt.Y(f"{col}:N", sort=sort_order, title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("rate:Q", title="Readmitted within 30 days (%)"), tooltip=tooltip)
        rule = alt.Chart(pd.DataFrame({"v": [overall]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="v:Q")
    else:
        bars = alt.Chart(table).mark_bar(color=BLUE, cornerRadiusEnd=4, size=36).encode(
            x=alt.X(f"{col}:N", sort=sort_order, title=label, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title="Readmitted within 30 days (%)"), tooltip=tooltip)
        rule = alt.Chart(pd.DataFrame({"v": [overall]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(y="v:Q")
    return (bars + rule).properties(height=height)


# ---------------------------------------------------------------- page

st.set_page_config(page_title="Readmission dashboard", layout="wide")

# Tab styling: pill-shaped tabs, the selected one filled blue. Uses semi-transparent colours so it
# works on both the light and dark Streamlit themes.
st.markdown("""
<style>
/* Tab bar: works with both older (baseweb) and newer (role-based) Streamlit tab markup */
.stTabs [role="tablist"] {
    gap: 0.5rem;
    flex-wrap: wrap;
    padding: 0.25rem 0 0.75rem 0;
    border-bottom: none !important;
    box-shadow: none !important;
}
.stTabs [role="tablist"]::before, .stTabs [role="tablist"]::after,
.stTabs [role="tab"]::before, .stTabs [role="tab"]::after,
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"],
.stTabs .react-aria-SelectionIndicator { display: none !important; }
.stTabs [role="tab"] {
    height: auto;
    padding: 0.55rem 1.1rem !important;
    margin: 0 !important;
    border-radius: 999px;
    border: 1px solid rgba(37, 125, 224, 0.35) !important;
    background: rgba(37, 125, 224, 0.06);
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.stTabs [role="tab"] p { font-size: 1rem; font-weight: 600; margin: 0; }
.stTabs [role="tab"]:hover {
    background: rgba(37, 125, 224, 0.14);
    border-color: #257de0 !important;
}
.stTabs [role="tab"][aria-selected="true"] {
    background: #257de0;
    border-color: #257de0 !important;
}
.stTabs [role="tab"][aria-selected="true"] p,
.stTabs [role="tab"][aria-selected="true"] span { color: #ffffff !important; }
.stTabs [role="tab"]:focus-visible { outline: 2px solid #257de0; outline-offset: 2px; }
</style>
""", unsafe_allow_html=True)

df, X, y, train_rows, val_rows, test_rows = prepare_data()
preprocessor, model, threshold = load_artifacts()
results = evaluate()
overall = y.mean() * 100

st.title("30-day hospital readmission dashboard")
st.caption("Diabetes 130-US Hospitals dataset (1999–2008). Course project for ITEC 3040, Group F. "
           "Not a clinical tool: results show associations, not causes, and must not be used to guide patient care.")

tab_overview, tab_cohort, tab_models, tab_drivers, tab_fair, tab_risk = st.tabs(
    [":material/dashboard: Overview", ":material/filter_alt: Cohort explorer", ":material/leaderboard: Model results",
     ":material/insights: What drives risk", ":material/balance: Fairness", ":material/person_search: Risk check"])

# ---- Overview
with tab_overview:
    xgb_auc = roc_auc_score(results["y_test"], results["scores"]["XGBoost"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hospital stays", f"{len(df):,}")
    c2.metric("Patients", f"{df['patient_nbr'].nunique():,}")
    c3.metric("Readmitted within 30 days", f"{overall:.1f}%")
    c4.metric("XGBoost ROC-AUC (test set)", f"{xgb_auc:.3f}", help="0.5 = random guessing, 1.0 = perfect ranking")

    st.markdown("Dashed line = overall readmission rate. Stays where the patient died were removed, "
                "since they cannot be readmitted.")
    left, right = st.columns(2)
    with left:
        st.subheader("Prior inpatient visits")
        t = rate_table(df.assign(v=df["number_inpatient"].map({0: "0", 1: "1", 2: "2", 3: "3+"})), "v",
                       order=["0", "1", "2", "3+"])
        st.altair_chart(rate_chart(t, "v", "Inpatient visits in the year before", overall), use_container_width=True)
    with right:
        st.subheader("Prior emergency visits")
        t = rate_table(df.assign(v=df["number_emergency"].map({0: "0", 1: "1", 2: "2", 3: "3+"})), "v",
                       order=["0", "1", "2", "3+"])
        st.altair_chart(rate_chart(t, "v", "Emergency visits in the year before", overall), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Discharge destination")
        t = rate_table(df, "discharge_disposition_id").sort_values("rate", ascending=False)
        st.altair_chart(rate_chart(t, "discharge_disposition_id", "Discharged to", overall,
                                   sort=list(t["discharge_disposition_id"]), horizontal=True),
                        use_container_width=True)
    with right:
        st.subheader("Age group")
        t = rate_table(df, "age", order=sorted(df["age"].unique()))
        st.altair_chart(rate_chart(t, "age", "Age group", overall), use_container_width=True)

# ---- Cohort explorer
with tab_cohort:
    st.markdown("Choose a group of stays to see how often they were readmitted. Leave a filter empty to include everyone.")
    f1c, f2c, f3c, f4c = st.columns(4)
    ages = f1c.multiselect("Age group", sorted(df["age"].unique()))
    discharge = f2c.multiselect("Discharged to", sorted(df["discharge_disposition_id"].unique()))
    adm_type = f3c.multiselect("Admission type", sorted(df["admission_type_id"].unique()))
    inpatient = f4c.multiselect("Prior inpatient visits", ["0", "1", "2", "3+"])
    f5c, f6c, f7c, f8c = st.columns(4)
    diag = f5c.multiselect("Primary diagnosis", sorted(df["diag_1"].unique()))
    insulin = f6c.selectbox("Insulin", ["Any", "Given", "Not given", "Dose changed"])
    gender = f7c.multiselect("Gender", sorted(df["gender"].unique()))
    race = f8c.multiselect("Race", sorted(df["race"].unique()))

    cohort = df
    if ages:
        cohort = cohort[cohort["age"].isin(ages)]
    if discharge:
        cohort = cohort[cohort["discharge_disposition_id"].isin(discharge)]
    if adm_type:
        cohort = cohort[cohort["admission_type_id"].isin(adm_type)]
    if inpatient:
        cohort = cohort[cohort["number_inpatient"].map({0: "0", 1: "1", 2: "2", 3: "3+"}).isin(inpatient)]
    if diag:
        cohort = cohort[cohort["diag_1"].isin(diag)]
    if insulin == "Given":
        cohort = cohort[cohort["insulin_given"] == 1]
    elif insulin == "Not given":
        cohort = cohort[cohort["insulin_given"] == 0]
    elif insulin == "Dose changed":
        cohort = cohort[cohort["insulin_changed"] == 1]
    if gender:
        cohort = cohort[cohort["gender"].isin(gender)]
    if race:
        cohort = cohort[cohort["race"].isin(race)]

    if len(cohort) == 0:
        st.warning("No stays match these filters.")
    else:
        rate = cohort["readmitted_30"].mean() * 100
        m1, m2, m3 = st.columns(3)
        m1.metric("Stays in this group", f"{len(cohort):,}")
        m2.metric("Readmitted within 30 days", f"{rate:.1f}%")
        m3.metric("Compared with all stays", f"{rate - overall:+.1f} points")
        st.caption(f"{len(cohort) / len(df) * 100:.1f}% of all stays, {cohort['patient_nbr'].nunique():,} patients. "
                   f"Overall rate for all stays: {overall:.1f}%.")
        if len(cohort) < 200:
            st.info("This group is small, so its rate can change a lot with a few stays.")

        breakdown_options = {"Discharge destination": "discharge_disposition_id", "Age group": "age",
                             "Primary diagnosis": "diag_1", "Admission type": "admission_type_id",
                             "Admission source": "admission_source_id", "Prior inpatient visits": "number_inpatient",
                             "Prior emergency visits": "number_emergency", "Number of diagnoses": "number_diagnoses"}
        label = st.selectbox("Break this group down by", list(breakdown_options))
        col = breakdown_options[label]
        t = rate_table(cohort, col)
        t = t[t["stays"] >= 20]
        if col in ("number_inpatient", "number_emergency", "number_diagnoses", "age"):
            sort = sorted(t[col], key=lambda v: (len(v), v))
            st.altair_chart(rate_chart(t, col, label, overall, sort=sort), use_container_width=True)
        else:
            t = t.sort_values("rate", ascending=False)
            st.altair_chart(rate_chart(t, col, label, overall, sort=list(t[col]), horizontal=True,
                                       height=max(160, 32 * len(t))), use_container_width=True)
        st.caption("Groups with fewer than 20 stays are hidden. Dashed line = overall rate for all stays.")

# ---- Model results
with tab_models:
    y_test = results["y_test"]
    st.markdown(f"All results are on the **test set**: {len(y_test):,} stays ({int(y_test.sum()):,} readmitted within "
                "30 days) that no model saw during training or tuning. A stay is flagged when its predicted risk is at "
                "or above the model's threshold, which was chosen on the validation set.")

    rows = {name: metrics(y_test, results["scores"][name], results["thresholds"][name])
            for name in ["Baseline", "Decision tree", "XGBoost"]}
    table = pd.DataFrame(rows).T
    table.index = ["Baseline (majority class)", f"Decision tree (depth {results['best_depth']})", "XGBoost"]
    st.dataframe(table.style.format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]}
                                    | {"Flagged": "{:,}"}), use_container_width=True)
    st.caption("Precision: of the flagged stays, the share really readmitted. Recall: of the readmitted stays, the "
               "share flagged. ROC-AUC: how well the model ranks risky stays above others (0.5 = random). "
               "The baseline flags nobody, so its accuracy is high but it catches no readmissions.")

    left, right = st.columns(2)
    with left:
        st.subheader("ROC curves")
        curves = []
        for name in ["XGBoost", "Decision tree", "Baseline"]:
            fpr, tpr, _ = roc_curve(y_test, results["scores"][name])
            auc = roc_auc_score(y_test, results["scores"][name])
            curves.append(pd.DataFrame({"False alarm rate": fpr, "Recall": tpr, "Model": f"{name} ({auc:.3f})"}))
        curves = pd.concat(curves)
        domain = [f"{n} ({roc_auc_score(y_test, results['scores'][n]):.3f})" for n in ["XGBoost", "Decision tree", "Baseline"]]
        roc = alt.Chart(curves).mark_line(strokeWidth=2).encode(
            x=alt.X("False alarm rate:Q", title="False alarm rate (1 − specificity)"),
            y=alt.Y("Recall:Q", title="Recall (true positive rate)"),
            color=alt.Color("Model:N", scale=alt.Scale(domain=domain, range=[BLUE, ORANGE, GREY]),
                            legend=alt.Legend(orient="bottom-right", title="Model (ROC-AUC)")),
            tooltip=["Model:N", alt.Tooltip("False alarm rate:Q", format=".2f"), alt.Tooltip("Recall:Q", format=".2f")])
        st.altair_chart(roc.properties(height=360), use_container_width=True)

    with right:
        st.subheader("Try a different XGBoost threshold")
        t = st.slider("Threshold", 0.05, 0.50, float(round(threshold, 2)), 0.01,
                      help="Lower = flag more stays: catch more readmissions, but more false alarms.")
        pred = (results["scores"]["XGBoost"] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Caught", f"{tp:,}", help=f"Out of {tp + fn:,} stays actually readmitted")
        k2.metric("Recall", f"{tp / (tp + fn):.2f}")
        k3.metric("Stays flagged", f"{tp + fp:,}")
        k4.metric("Precision", f"{tp / max(tp + fp, 1):.2f}")
        st.caption(f"{tp:,} of {tp + fn:,} readmissions caught; {fp:,} false alarms.")
        cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actually not readmitted", "Actually readmitted"],
                          columns=["Not flagged", "Flagged"])
        st.dataframe(cm.style.format("{:,}"), use_container_width=True)
        st.caption(f"The threshold chosen on validation is {threshold:.2f} (best F1 score).")

# ---- What drives risk
with tab_drivers:
    st.markdown("Which features push XGBoost's predictions up or down the most, measured with **SHAP values** on "
                "1,000 test stays. Each original feature's one-hot columns are added together, so each bar is one "
                "feature. A longer bar means the feature changes the predicted risk more.")
    imp = results["importance"].head(15).rename("importance").reset_index()
    imp.columns = ["feature", "importance"]
    imp["label"] = [PLAIN_NAMES.get(f, f.replace("_given", "").capitalize() + " given") for f in imp["feature"]]
    chart = alt.Chart(imp).mark_bar(color=BLUE, cornerRadiusEnd=4, height=18).encode(
        y=alt.Y("label:N", sort=list(imp["label"]), title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("importance:Q", title="Average impact on predicted risk (mean |SHAP value|)"),
        tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("feature:N", title="Column"),
                 alt.Tooltip("importance:Q", format=".3f")])
    st.altair_chart(chart.properties(height=520), use_container_width=True)
    st.caption("This shows what the model relies on, not what causes readmission. A feature can rank high because it "
               "stands in for something not in the data, such as how sick the patient is overall.")

# ---- Fairness
with tab_fair:
    st.markdown("Race and gender are **not** used by the model, but other features can stand in for them. These tables "
                "check whether XGBoost works about equally well for each group on the test set. Groups with fewer "
                "than 100 stays are left out.")
    info = results["test_info"].copy()
    info["actual"] = results["y_test"]
    info["score"] = results["scores"]["XGBoost"]
    info["flagged"] = (info["score"] >= threshold).astype(int)
    for col, label in [("race", "Race"), ("gender", "Gender")]:
        rows = []
        for group, part in info.groupby(col):
            if len(part) < 100:
                continue
            rows.append({label: group, "Stays": len(part),
                         "Readmitted <30 days (%)": part["actual"].mean() * 100,
                         "Flagged (%)": part["flagged"].mean() * 100,
                         "Recall": recall_score(part["actual"], part["flagged"], zero_division=0),
                         "Precision": precision_score(part["actual"], part["flagged"], zero_division=0),
                         "ROC-AUC": roc_auc_score(part["actual"], part["score"])})
        st.subheader(label)
        st.dataframe(pd.DataFrame(rows).set_index(label).style.format(
            {"Stays": "{:,}", "Readmitted <30 days (%)": "{:.1f}", "Flagged (%)": "{:.1f}",
             "Recall": "{:.3f}", "Precision": "{:.3f}", "ROC-AUC": "{:.3f}"}), use_container_width=True)
    st.caption("Look for large gaps, especially in recall (the share of real readmissions the model catches). "
               "Small groups have few readmissions, so their numbers are less certain.")

# ---- Risk check
with tab_risk:
    st.markdown("Enter one hospital stay to get the model's predicted risk of readmission within 30 days.")
    encoder = preprocessor.named_transformers_["cat"]
    options = {c: [str(v) for v in cats] for c, cats in zip(encoder.feature_names_in_, encoder.categories_)}

    def pick(container, col, default):
        values = options[col]
        return container.selectbox(PLAIN_NAMES.get(col, col), values,
                                   index=values.index(default) if default in values else 0)

    with st.form("risk_form"):
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Admission**")
            enc = {"age": pick(a, "age", "[70-80)"),
                   "admission_type_id": pick(a, "admission_type_id", "Emergency"),
                   "admission_source_id": pick(a, "admission_source_id", "Emergency room"),
                   "discharge_disposition_id": pick(a, "discharge_disposition_id", "Home"),
                   "medical_specialty": pick(a, "medical_specialty", "InternalMedicine")}
        with b:
            st.markdown("**Stay and prior visits**")
            enc["time_in_hospital"] = b.number_input("Days in hospital", 1, 14, 5)
            enc["num_lab_procedures"] = b.number_input("Lab procedures", 1, 132, 40)
            enc["num_procedures"] = b.number_input("Other procedures", 0, 6, 1)
            enc["num_medications"] = b.number_input("Number of medications", 1, 81, 15)
            enc["number_outpatient"] = b.number_input("Outpatient visits, prior year (3 = 3 or more)", 0, 3, 0)
            enc["number_emergency"] = b.number_input("Emergency visits, prior year (3 = 3 or more)", 0, 3, 0)
            enc["number_inpatient"] = b.number_input("Inpatient visits, prior year (3 = 3 or more)", 0, 3, 1)
            enc["number_diagnoses"] = b.number_input("Number of diagnoses (9 = 9 or more)", 1, 9, 7)
        with c:
            st.markdown("**Diagnoses and tests**")
            enc["diag_1"] = pick(c, "diag_1", "Circulatory")
            enc["diag_2"] = pick(c, "diag_2", "Diabetes")
            enc["diag_3"] = pick(c, "diag_3", "Circulatory")
            enc["max_glu_serum"] = pick(c, "max_glu_serum", "None")
            enc["A1Cresult"] = pick(c, "A1Cresult", "None")
            enc["diabetesMed"] = pick(c, "diabetesMed", "Yes")

        st.markdown("**Medications during the stay**")
        binary_cols = [col for col in preprocessor.feature_names_in_ if col not in enc]
        defaults = {"change": 1, "insulin_given": 1, "metformin_given": 1}
        med_cols = st.columns(4)
        for i, col in enumerate(binary_cols):
            label = PLAIN_NAMES.get(col, col.replace("_given", "").capitalize() + " given")
            enc[col] = int(med_cols[i % 4].checkbox(label, value=bool(defaults.get(col, 0))))

        submitted = st.form_submit_button("Predict readmission risk", type="primary")

    if submitted:
        row = pd.DataFrame([{col: enc[col] for col in preprocessor.feature_names_in_}])
        probability = float(model.predict_proba(preprocessor.transform(row))[:, 1][0])
        flagged = probability >= threshold
        percentile = (results["scores"]["XGBoost"] < probability).mean() * 100
        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted risk of readmission within 30 days", f"{probability * 100:.1f}%")
        r2.metric("Higher than", f"{percentile:.0f}% of test stays")
        r3.metric("Model decision", "Flag for follow-up" if flagged else "Not flagged")
        st.caption(f"Overall readmission rate: {overall:.1f}%. The model flags a stay at or above "
                   f"{threshold * 100:.0f}% predicted risk.")
        if flagged:
            st.warning(f"The predicted risk is at or above the {threshold:.2f} threshold, so this stay would be flagged "
                       "for follow-up. Remember that most flagged stays are not readmitted (precision is about 0.2).")
        else:
            st.success(f"The predicted risk is below the {threshold:.2f} threshold, so this stay would not be flagged. "
                       "A low score does not mean no risk, and must not be used to deny follow-up care.")
