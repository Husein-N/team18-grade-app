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

# ---------- example students ----------
# "Typical student" = the most common answer in our data for every input.
# Students 78 and 347 are real students from our TEST set (the model never saw them in training).
TYPICAL = {
    "failures": 0, "higher": "Yes", "studytime": 2, "absences": 0, "schoolsup": "No",
    "school": "GP", "sex": "F", "age": 17, "dalc": 1, "walc": 1,
    "address": "U", "famsize": "GT3", "pstatus": "T", "medu": 2, "fedu": 2,
    "mjob": "other", "fjob": "other", "reason": "course", "guardian": "mother", "traveltime": 1,
    "famsup": "Yes", "paid": "No", "activities": "No", "nursery": "Yes", "internet": "Yes",
    "romantic": "No", "famrel": 4, "freetime": 3, "goout": 3, "health": 5,
}
EXAMPLES = {
    "Typical student": (TYPICAL, None),
    "Student 78 (test set)": ({
        **TYPICAL, "failures": 3, "higher": "No", "studytime": 1, "schoolsup": "Yes", "sex": "M",
        "fedu": 1, "reason": "home", "traveltime": 2, "activities": "Yes",
        "freetime": 5, "goout": 1, "health": 3}, 10),
    "Student 347 (test set)": ({
        **TYPICAL, "studytime": 3, "address": "R", "medu": 4, "fedu": 4, "mjob": "services",
        "fjob": "services", "reason": "reputation", "traveltime": 2, "activities": "Yes",
        "famrel": 5, "goout": 4}, 8),
}


def load_example():
    """Copy the chosen example into all input widgets (each widget has a key with the same name)."""
    values, _ = EXAMPLES[st.session_state["example"]]
    for key, value in values.items():
        st.session_state[key] = value


# first run: fill every input with the typical student
if "failures" not in st.session_state:
    st.session_state["example"] = "Typical student"
    load_example()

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

st.selectbox("Load an example student (or change the inputs yourself)", list(EXAMPLES),
             key="example", on_change=load_example)

yes_no = {"Yes": 1, "No": 0}

# ---------- main inputs (strongest effects in our analysis) ----------
# every widget has a key, so load_example() can fill it; values come from st.session_state
st.subheader("Main details")
c1, c2 = st.columns(2)
with c1:
    failures = st.selectbox("Past class failures", [0, 1, 2, 3], key="failures")
    higher = st.radio("Wants to go to university?", ["Yes", "No"], horizontal=True, key="higher")
    studytime = st.selectbox(
        "Weekly study time", [1, 2, 3, 4], key="studytime",
        format_func=lambda v: {1: "< 2 hours", 2: "2-5 hours", 3: "5-10 hours", 4: "> 10 hours"}[v])
    absences = st.number_input("Number of school absences", min_value=0, max_value=32, key="absences",
                               help="0-32: the range of absences in our data")
    schoolsup = st.radio("Extra school support", ["No", "Yes"], horizontal=True, key="schoolsup")
with c2:
    school = st.selectbox("School", ["GP", "MS"], key="school",
                          format_func=lambda v: {"GP": "Gabriel Pereira (GP)", "MS": "Mousinho da Silveira (MS)"}[v])
    sex = st.radio("Sex", ["F", "M"], horizontal=True, key="sex")
    age = st.slider("Age", 15, 22, key="age")
    dalc = st.slider("Weekday alcohol use (1 = very low, 5 = very high)", 1, 5, key="dalc")
    walc = st.slider("Weekend alcohol use (1 = very low, 5 = very high)", 1, 5, key="walc")

# ---------- other details (defaults = most common value in the data) ----------
edu = {0: "None", 1: "Primary (4th grade)", 2: "5th-9th grade", 3: "Secondary", 4: "Higher education"}
jobs = ["at_home", "health", "other", "services", "teacher"]
with st.expander("More details (optional - defaults are the most common answers)"):
    d1, d2 = st.columns(2)
    with d1:
        address = st.selectbox("Home address", ["U", "R"], key="address",
                               format_func=lambda v: {"U": "Urban", "R": "Rural"}[v])
        famsize = st.selectbox("Family size", ["GT3", "LE3"], key="famsize",
                               format_func=lambda v: {"GT3": "More than 3", "LE3": "3 or fewer"}[v])
        pstatus = st.selectbox("Parents' status", ["T", "A"], key="pstatus",
                               format_func=lambda v: {"T": "Living together", "A": "Apart"}[v])
        medu = st.selectbox("Mother's education", list(edu), key="medu", format_func=edu.get)
        fedu = st.selectbox("Father's education", list(edu), key="fedu", format_func=edu.get)
        mjob = st.selectbox("Mother's job", jobs, key="mjob")
        fjob = st.selectbox("Father's job", jobs, key="fjob")
        reason = st.selectbox("Reason for choosing school", ["course", "home", "other", "reputation"], key="reason")
        guardian = st.selectbox("Guardian", ["mother", "father", "other"], key="guardian")
        traveltime = st.selectbox("Home to school travel", [1, 2, 3, 4], key="traveltime",
                                  format_func=lambda v: {1: "< 15 min", 2: "15-30 min", 3: "30-60 min", 4: "> 1 hour"}[v])
    with d2:
        famsup = st.radio("Family study support", ["Yes", "No"], horizontal=True, key="famsup")
        paid = st.radio("Paid extra classes", ["No", "Yes"], horizontal=True, key="paid")
        activities = st.radio("Extra-curricular activities", ["No", "Yes"], horizontal=True, key="activities")
        nursery = st.radio("Attended nursery school", ["Yes", "No"], horizontal=True, key="nursery")
        internet = st.radio("Internet at home", ["Yes", "No"], horizontal=True, key="internet")
        romantic = st.radio("In a relationship", ["No", "Yes"], horizontal=True, key="romantic")
        famrel = st.slider("Family relationship quality (1-5)", 1, 5, key="famrel")
        freetime = st.slider("Free time after school (1-5)", 1, 5, key="freetime")
        goout = st.slider("Going out with friends (1-5)", 1, 5, key="goout")
        health = st.slider("Health status (1 = very bad, 5 = very good)", 1, 5, key="health")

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

    # if a real test student is loaded and nothing was changed, show the real grade too
    values, real = EXAMPLES[st.session_state["example"]]
    if real is not None and all(st.session_state[k] == v for k, v in values.items()):
        st.write(f"📌 This is a real student from our test set. **Real final grade: {real}** "
                 f"(error {real - grade:+.1f} points).")
