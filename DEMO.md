# Demo plan – Team 18 (3 minutes + 3 minutes questions)

## Before the demo (16:30)

- [ ] Open the live app link on the demo laptop **and** on a phone → wakes the app up (free apps sleep).
- [ ] Click Predict once to check it works.
- [ ] Backup ready: on the laptop, in the project folder, run `streamlit run app.py` and leave the tab open (http://localhost:8501).
- [ ] Phone hotspot ready in case the room Wi-Fi fails.
- [ ] Browser zoom about 110–125%, so the examiner can read the screen.

## Script

| Time | Who | What to do and say |
|---|---|---|
| 0:00–0:30 | **C** | **The problem.** "Our app predicts a student's final Portuguese grade, from 0 to 20, at the start of the year, before any exams. We trained it on the UCI Student Performance data: 634 students from two Portuguese schools. The idea is an early warning for teachers." |
| 0:30–1:00 | **B** | **The model.** Open "How good is the model?". "We compared four models. SVR was best: on average it's off by about 1.9 points, RMSE 2.39, which is better than just guessing the average grade, 2.86. It's only slightly better than Linear Regression. The model is saved as one Pipeline, so the app gives it raw inputs and never retrains." |
| 1:00–2:00 | **A** | **Live demo.** Choose **Student 78** → Predict. "Three past failures, little study, no plans for university. Predicted 9.7, so at risk. His real grade was 10." Then choose **Student 347** → Predict. "This student looks perfect on paper. Predicted 13.6, but her real grade was 8. She was already weak during the year, and our inputs can't see that." Change **Past failures** to 2 → Predict: "With two past failures it drops from 13.6 to 10.9." |
| 2:00–2:30 | **B** | **What it does well.** "It ranks students in a sensible way: failures, no plans for university and alcohol use push the grade down. It's good for students in the middle range." |
| 2:30–3:00 | **C** | **Limitation + close.** "Its predictions stay between about 8 and 16, so it misses very weak and very strong students. With more time we'd predict pass or fail and add the first-period grade. Thank you." |

## If the examiner enters their own values

Let them choose. Say what you expect before clicking Predict (e.g. "more failures should lower the grade"). If the result looks odd, explain it calmly:
- **Study time "> 10 hours" gives a slightly lower grade than "5–10 hours"** → in our data, the grade stops rising after 5–10 hours (13.2 vs 13.1, only 35 students study > 10 h).
- **The grade never goes below ~8 or above ~16** → the model "plays safe" and pulls predictions to the middle (our error analysis).

## Backup plan

| Problem | What we do |
|---|---|
| App is sleeping ("Zzzz") | Click "Yes, get this app back up", wait about 30 s; meanwhile C explains the problem. |
| Link does not open / no internet | Switch to the laptop tab http://localhost:8501 (started at 16:30). Say: "Same app, same model file, running locally." |
| Laptop backup fails too | Phone hotspot + live link on the phone. |

## Likely questions about the app

| Question | Short answer | Who |
|---|---|---|
| How does the app use your model? | It loads `model.joblib` once (cached) and calls `predict` on one row built from the inputs. It never retrains. | B |
| Why a Pipeline? | Our model needs scaling and one-hot encoding. Saving them with the SVR means the app can pass raw values like "MS" or "teacher". | B |
| Is this the same model as in your report? | Yes. `save_model.py` checks it gives the same predictions as our notebook, and `check_model.py` shows RMSE 2.389, as in the report. | B |
| Why not show all 30 inputs at the top? | Too many for a quick demo. The 8 strongest are in "Main details", the others use the most common value but can be changed. | A |
| Why is absences limited to 32? | 32 is the maximum in our data; the model has not learned anything about higher values. | A |
| What are students 78 and 347? | Real students from our test set, so the model never saw them during training. | A |
| How accurate is a single prediction? | On average about ±1.9 points (MAE), but bigger for very low or very high grades. | C |
| Why must the scikit-learn version be 1.9.1? | The model was saved with 1.9.1. Another version may not load it or may give different results. | B |
| What would you improve? | Predict pass/fail, add the first-period grade, and keep the students with G3 = 0 as "did not complete". | C |
