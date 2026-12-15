# save_model.py - Team 18 Grade Predictors
# Saves our final model (SVR) for the Streamlit app as ONE scikit-learn Pipeline.
# Our submitted notebook (18_Week4_FinalNotebook.ipynb) is NOT changed.
# This script repeats the notebook's steps, then checks that the Pipeline gives
# exactly the same predictions as the notebook's SVR (cells 28-31 and 46).
# Run once:  python save_model.py   (needs student-por.csv in the same folder)

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

# ---------- same steps as notebook sections 1.0-1.4 ----------
df = pd.read_csv('student-por.csv', sep = ';')        # cell 2
df = df[df['G3'] > 0]                                 # cell 23: drop the 15 "no grade" zeros
df = df.drop(columns = ['G1', 'G2'])                  # cell 25

df['total_alc'] = df['Dalc'] + df['Walc']             # cell 26
df = df.drop(columns = ['Dalc', 'Walc'])
df['log_absences'] = np.log1p(df['absences'])         # cell 27
df = df.drop(columns = ['absences'])

yes_no = ['schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']
for col in yes_no:                                    # cell 28: yes = 1, no = 0
    df[col] = df[col].map({'yes': 1, 'no': 0})

cat_cols = ['school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob', 'reason', 'guardian']
num_cols = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
            'famrel', 'freetime', 'goout', 'health', 'total_alc', 'log_absences']   # cell 30

# ---------- 1) the notebook's model, exactly as in cells 28-31 and 46 ----------
df_nb = pd.get_dummies(df, columns = cat_cols, drop_first = True, dtype = int)
X_nb = df_nb.drop(columns = ['G3'])
y = df_nb['G3']
X_train_nb, X_test_nb, y_train, y_test = train_test_split(X_nb, y, test_size = 0.2, random_state = 42)

scaler = StandardScaler()
scaler.fit(X_train_nb[num_cols])
X_train_nb[num_cols] = scaler.transform(X_train_nb[num_cols])
X_test_nb[num_cols] = scaler.transform(X_test_nb[num_cols])

svr = SVR()
svr.fit(X_train_nb, y_train)
pred_nb = svr.predict(X_test_nb)

# ---------- 2) the same model as ONE Pipeline (for the app) ----------
# the text columns are NOT encoded yet, the Pipeline does it, so the app can give raw inputs
X_raw = df.drop(columns = ['G3'])[num_cols + yes_no + cat_cols]
X_train, X_test, y_train2, y_test2 = train_test_split(X_raw, df['G3'], test_size = 0.2, random_state = 42)

prep = ColumnTransformer([
    ('num', StandardScaler(), num_cols),                         # same scaling as cell 31 (fit on train only)
    ('cat', OneHotEncoder(drop = 'first'), cat_cols),            # same as get_dummies(drop_first = True)
    ('yes_no', 'passthrough', yes_no),                           # 0/1 columns stay 0/1, as in the notebook
])
model = Pipeline([('prep', prep), ('svr', SVR())])               # SVR(rbf, C=1), our final model
model.fit(X_train, y_train2)
pred_pipe = model.predict(X_test)

# ---------- 3) check: Pipeline = notebook model ----------
print('same 507 train / 127 test students:', (X_train.index == X_train_nb.index).all())
print('features after encoding:', model.named_steps['prep'].transform(X_train.head(1)).shape[1], '(notebook: 38)')
print('largest difference in the 127 test predictions:', np.abs(pred_pipe - pred_nb).max())
assert np.allclose(pred_pipe, pred_nb), 'Pipeline and notebook SVR are different!'

for name, p in [('notebook SVR', pred_nb), ('Pipeline    ', pred_pipe)]:
    print(f'{name}  RMSE {np.sqrt(mean_squared_error(y_test, p)):.3f} | '
          f'MAE {mean_absolute_error(y_test, p):.3f} | R2 {r2_score(y_test, p):.3f}')
print('student 78 (slide 1): predicted', round(model.predict(X_raw.loc[[78]])[0], 1), '| real', df.loc[78, 'G3'])

joblib.dump(model, 'model.joblib')
print('saved model.joblib')
