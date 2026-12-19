# check_model.py - Team 18 Grade Predictors
# Quick test that the saved model (model.joblib) is our final SVR from the project.
# It does NOT train anything: it only loads model.joblib and predicts.
# Run:  python check_model.py   (needs model.joblib and student-por.csv in the same folder)

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

model = joblib.load('model.joblib')                  # the same file the app loads

# raw data, with the same feature engineering as in the app
df = pd.read_csv('student-por.csv', sep = ';')
df = df[df['G3'] > 0]                                # same cleaning as the project (634 students)
X = df.drop(columns = ['G1', 'G2', 'G3'])
X['total_alc'] = X['Dalc'] + X['Walc']               # engineered feature 1
X['log_absences'] = np.log1p(X['absences'])          # engineered feature 2
X = X.drop(columns = ['Dalc', 'Walc', 'absences'])
for col in ['schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']:
    X[col] = X[col].map({'yes': 1, 'no': 0})         # yes = 1, no = 0
y = df['G3']

# same split as the project, so we can compare with our report
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
pred = model.predict(X_test)

print('test students:', len(y_test))
print(f'RMSE {np.sqrt(mean_squared_error(y_test, pred)):.3f}   (report: 2.389)')
print(f'MAE  {mean_absolute_error(y_test, pred):.3f}   (report: 1.911)')
print(f'R2   {r2_score(y_test, pred):.3f}   (report: 0.304)')

# the two demo students
for i in [78, 347]:
    print(f'student {i}: predicted {model.predict(X.loc[[i]])[0]:.1f} | real {y[i]}')
