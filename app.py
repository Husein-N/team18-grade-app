# app.py - Team 18 Grade Predictors
# Streamlit app: predicts a student's final Portuguese grade (G3, 0-20) with our saved SVR model.
# Run locally:  streamlit run app.py

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Grade Predictor", page_icon="🎓")


@st.cache_resource                     # load the model ONCE, never retrain
def load_model():
    return joblib.load("model.joblib")


model = load_model()

# ---------- title and description ----------
st.title("🎓 Student Final Grade Predictor")
st.write(
    "This app predicts a student's **final Portuguese grade (G3, from 0 to 20)** "
    "from background and study habits, before any period grades are known. "
    "It can work as an early warning for students who may need help."
)

with st.sidebar:
    st.header("About the model")
    st.write("**Model:** Support Vector Regression (RBF kernel, C=1)")
    st.write("**Data:** UCI Student Performance, Portuguese class (634 students after cleaning)")
    st.write("**Test RMSE:** 2.39 points  \n**Test R²:** 0.30  \n**Mean baseline RMSE:** 2.86")
    st.caption("G1 and G2 (period grades) are not used, so the prediction can be made early in the year.")
    st.caption("Team 18 - Grade Predictors | Intro to ML")

# ---------- model quality, on the main page so it is visible on phones too ----------
with st.expander("How good is the model?"):
    st.write("We compared 4 models on the same 127 test students "
             "(5-fold cross-validation on the 507 training students):")
    st.table(pd.DataFrame({
        "Model": ["Linear Regression (baseline)", "KNN (k=11)", "Decision Tree (depth 3)", "SVR (rbf, C=1)"],
        "RMSE": [2.45, 2.45, 2.57, 2.39],
        "MAE": [1.96, 1.97, 2.09, 1.91],
        "Test R²": [0.27, 0.27, 0.19, 0.30],
        "CV R²": [0.29, 0.24, 0.26, 0.30],
    }).set_index("Model"))
    st.write("**SVR** had the best scores on every metric, so the app uses it. "
             "But it is only slightly better than Linear Regression: the difference in CV R² "
             "(0.30 vs 0.29) is smaller than the variation between folds. "
             "Always predicting the average grade would give RMSE 2.86.")

yes_no = {"Yes": 1, "No": 0}

# ---------- main inputs (strongest effects in our analysis) ----------
st.subheader("Main details")
c1, c2 = st.columns(2)
with c1:
    failures = st.selectbox("Past class failures", [0, 1, 2, 3], index=0)
    higher = st.radio("Wants to go to university?", ["Yes", "No"], horizontal=True)
    studytime = st.selectbox(
        "Weekly study time", [1, 2, 3, 4], index=1,
        format_func=lambda v: {1: "< 2 hours", 2: "2-5 hours", 3: "5-10 hours", 4: "> 10 hours"}[v])
    absences = st.number_input("Number of school absences", min_value=0, max_value=93, value=0)
    schoolsup = st.radio("Extra school support", ["No", "Yes"], horizontal=True)
with c2:
    school = st.selectbox("School", ["GP", "MS"],
                          format_func=lambda v: {"GP": "Gabriel Pereira (GP)", "MS": "Mousinho da Silveira (MS)"}[v])
    sex = st.radio("Sex", ["F", "M"], horizontal=True)
    age = st.slider("Age", 15, 22, 17)
    dalc = st.slider("Weekday alcohol use (1 = very low, 5 = very high)", 1, 5, 1)
    walc = st.slider("Weekend alcohol use (1 = very low, 5 = very high)", 1, 5, 1)

# ---------- other details (defaults = most common value in the data) ----------
edu = {0: "None", 1: "Primary (4th grade)", 2: "5th-9th grade", 3: "Secondary", 4: "Higher education"}
jobs = ["at_home", "health", "other", "services", "teacher"]
with st.expander("More details (optional - defaults are the most common answers)"):
    d1, d2 = st.columns(2)
    with d1:
        address = st.selectbox("Home address", ["U", "R"], format_func=lambda v: {"U": "Urban", "R": "Rural"}[v])
        famsize = st.selectbox("Family size", ["GT3", "LE3"], format_func=lambda v: {"GT3": "More than 3", "LE3": "3 or fewer"}[v])
        pstatus = st.selectbox("Parents' status", ["T", "A"], format_func=lambda v: {"T": "Living together", "A": "Apart"}[v])
        medu = st.selectbox("Mother's education", list(edu), index=2, format_func=edu.get)
        fedu = st.selectbox("Father's education", list(edu), index=2, format_func=edu.get)
        mjob = st.selectbox("Mother's job", jobs, index=2)
        fjob = st.selectbox("Father's job", jobs, index=2)
        reason = st.selectbox("Reason for choosing school", ["course", "home", "other", "reputation"])
        guardian = st.selectbox("Guardian", ["mother", "father", "other"])
        traveltime = st.selectbox("Home to school travel", [1, 2, 3, 4],
                                  format_func=lambda v: {1: "< 15 min", 2: "15-30 min", 3: "30-60 min", 4: "> 1 hour"}[v])
    with d2:
        famsup = st.radio("Family study support", ["Yes", "No"], horizontal=True)
        paid = st.radio("Paid extra classes", ["No", "Yes"], horizontal=True)
        activities = st.radio("Extra-curricular activities", ["No", "Yes"], horizontal=True)
        nursery = st.radio("Attended nursery school", ["Yes", "No"], horizontal=True)
        internet = st.radio("Internet at home", ["Yes", "No"], horizontal=True)
        romantic = st.radio("In a relationship", ["No", "Yes"], horizontal=True)
        famrel = st.slider("Family relationship quality (1-5)", 1, 5, 4)
        freetime = st.slider("Free time after school (1-5)", 1, 5, 3)
        goout = st.slider("Going out with friends (1-5)", 1, 5, 3)
        health = st.slider("Health status (1 = very bad, 5 = very good)", 1, 5, 5)

# ---------- prediction ----------
if st.button("Predict", type="primary", width="stretch"):
    # one row with the same columns and the same feature engineering as in training
    X = pd.DataFrame([{
        "age": age, "Medu": medu, "Fedu": fedu, "traveltime": traveltime,
        "studytime": studytime, "failures": failures, "famrel": famrel,
        "freetime": freetime, "goout": goout, "health": health,
        "total_alc": dalc + walc,                 # engineered feature 1
        "log_absences": np.log1p(absences),       # engineered feature 2
        "schoolsup": yes_no[schoolsup], "famsup": yes_no[famsup], "paid": yes_no[paid],
        "activities": yes_no[activities], "nursery": yes_no[nursery], "higher": yes_no[higher],
        "internet": yes_no[internet], "romantic": yes_no[romantic],
        "school": school, "sex": sex, "address": address, "famsize": famsize,
        "Pstatus": pstatus, "Mjob": mjob, "Fjob": fjob, "reason": reason, "guardian": guardian,
    }])
    grade = float(np.clip(model.predict(X)[0], 0, 20))   # keep the result inside the 0-20 scale

    st.success(f"### Predicted final grade: {grade:.1f} / 20")
    st.write(f"On average the model is off by about **1.9 points** (MAE), so the real grade "
             f"is roughly between **{max(grade - 1.9, 0):.1f}** and **{min(grade + 1.9, 20):.1f}**.")
    if grade < 10:
        st.warning("Below 10 = risk of failing. This student may need extra support.")
    else:
        st.info("10 or above = expected to pass.")
