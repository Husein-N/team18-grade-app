# 🎓 Student Final Grade Predictor

**Team 18 – Grade Predictors** | Introduction to Machine Learning, Final Exam

A Streamlit web app that predicts a student's **final Portuguese grade (G3, 0–20)** from background and study habits, **before any period grades (G1, G2) are known**. It can be used early in the school year as a warning for students who may need extra help.

**▶ Live app:** https://grade-forecast.streamlit.app/

## How to use the app

1. Open the link (no login needed, works on a phone too).
2. Choose an example in **"Load an example student"**, or change the inputs yourself:
   - **Main details**: the inputs with the strongest effect in our analysis (past failures, wanting to go to university, study time, absences, extra school support, school, age, alcohol use).
   - **More details**: the other inputs. They start with the most common answer in our data.
3. Click **Predict**. The app shows the predicted grade out of 20, a rough range (± 1.9 points, the model's average error) and whether the student is at risk of failing (below 10).
4. For the two real test students (78 and 347), the app also shows their **real** final grade, so you can see how close the prediction is.

## Model

| | |
|---|---|
| Model | Support Vector Regression (RBF kernel, C = 1) |
| Data | [UCI Student Performance](https://archive.ics.uci.edu/dataset/320), Portuguese course (`student-por.csv`), 634 students after removing 15 "no grade" zeros |
| Inputs | 29 model inputs → 38 features after encoding (G1 and G2 are not used) |
| Split | 80/20 train/test, `random_state = 42` (507 / 127 students) |
| Test RMSE | **2.39** (always predicting the mean: 2.86) |
| Test MAE | 1.91 (on average the prediction is off by about 1.9 points) |
| Test R² | 0.30 |

We compared four models (Linear Regression, KNN, Decision Tree, SVR). SVR had the best scores on every metric, but it is only slightly better than Linear Regression (CV R² 0.30 vs 0.29). The full comparison is in the app under **"How good is the model?"**.

The scaling (StandardScaler on 12 numeric columns) and one-hot encoding are saved together with the SVR in one scikit-learn **Pipeline**, so the app can give the model raw inputs. The app loads the saved model once and never retrains it.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `model.joblib` | Saved Pipeline (preprocessing + SVR) loaded by the app |
| `requirements.txt` | Library versions (the same scikit-learn version, 1.9.1, that saved the model) |
| `save_model.py` | Repeats the steps of our final project notebook, checks that the Pipeline gives the same predictions as the notebook's SVR, and saves `model.joblib` |
| `check_model.py` | Loads `model.joblib` and checks that it gives our report's results (RMSE 2.389) and the two demo predictions |
| `student-por.csv` | Dataset, used only by `save_model.py` and `check_model.py` |
| `DEMO.md` | Our 3-minute demo plan and backup plan |

## Run locally (also our backup for the demo)

```bash
pip install -r requirements.txt   # Python 3.13
python check_model.py             # optional: check the saved model
streamlit run app.py              # opens http://localhost:8501
```

## Team

| Member | Role in the project | Part of this app |
|---|---|---|
| [Zeinetula Ayan] | EDA Lead | Example students, input ranges |
| [Huseinjon Norzoda] | Modelling Lead | Saved Pipeline model, model comparison, `check_model.py` |
| [Yussupzhanov Nizhat] | Report & Presentation Lead | README, demo plan, app texts |

## Limitations

- R² is about 0.30: background and habits explain only part of the differences in grades.
- Predictions stay between about 8 and 16, so very low and very high grades are predicted less accurately.
- Students with G3 = 0 were removed, so the model cannot flag students who do not take the final exam.
- Absences are limited to 0–32 in the app, because that is the range in our data.

## Data source

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/320 (CC BY 4.0)
