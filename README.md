# 🎓 Student Final Grade Predictor

**Team 18 – Grade Predictors** | Introduction to Machine Learning, Final Exam

A Streamlit web app that predicts a student's **final Portuguese grade (G3, 0–20)** from background and study habits, **before any period grades (G1, G2) are known**. It can be used early in the school year as a warning for students who may need extra help.

**Live app:** https://grade-forecast.streamlit.app/   <!-- replace after deploying -->

## Model

| | |
|---|---|
| Model | Support Vector Regression (RBF kernel, C = 1) |
| Data | [UCI Student Performance](https://archive.ics.uci.edu/dataset/320), Portuguese course (`student-por.csv`), 634 students after removing 15 "no grade" zeros |
| Features | 29 inputs → 38 features after encoding (G1 and G2 not used) |
| Split | 80/20 train/test, `random_state = 42` (507 / 127 students) |
| Test RMSE | **2.39** (mean baseline: 2.86) |
| Test MAE | 1.91 |
| Test R² | 0.30 |

The scaling (StandardScaler on 12 numeric columns) and one-hot encoding are saved together with the SVR in one scikit-learn **Pipeline**, so the app can give the model raw inputs. The app loads the saved model and never retrains it.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `model.joblib` | Saved Pipeline (preprocessing + SVR) loaded by the app |
| `requirements.txt` | Library versions (same as used for training) |
| `save_model.py` | Repeats the steps of our final notebook, checks that the Pipeline gives the same predictions as the notebook's SVR, and saves `model.joblib` |
| `student-por.csv` | Dataset, needed only by `save_model.py` |

## Run locally

```bash
pip install -r requirements.txt   # Python 3.13
python save_model.py              # optional: rebuild and check model.joblib
streamlit run app.py              # opens http://localhost:8501
```

## Limitations

- R² is about 0.30: background and habits explain only part of the differences in grades.
- Predictions stay between about 8 and 15, so very low and very high grades are predicted less accurately.
- Students with G3 = 0 were removed, so the model cannot flag students who drop out.
