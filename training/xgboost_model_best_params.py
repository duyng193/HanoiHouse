import os
import sys
import time

import category_encoders as ce
import joblib as jl
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from feature_adder import FeatureAdder


DATASET_PATH = "data/cleaned_dataset_3.csv"
BEST_PARAMETERS_1_PATH = "results/xgboost_best_parameters_1.joblib"


df = pd.read_csv(DATASET_PATH)

X = df.iloc[:, 0:-1]
y = df.iloc[:, -1]
X = X.drop(columns=["dia_chi"], errors="ignore")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.1,
    shuffle=True,
    random_state=42,
)

cat_cols = sorted(X.select_dtypes(include="object").columns.tolist())

preprocessor = ColumnTransformer(
    [
        ("cat", ce.TargetEncoder(cols=cat_cols, smoothing=1000), cat_cols),
    ],
    remainder="passthrough",
)

pipeline = Pipeline(
    [
        ("add_features", FeatureAdder()),
        ("preprocessor", preprocessor),
        (
            "xgb",
            XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_jobs=1,
                tree_method="hist",
            ),
        ),
    ]
)

xgb_parameters_grid = {
    "xgb__n_estimators": [300, 500, 700, 900, 1200],
    "xgb__learning_rate": [0.02, 0.03, 0.04, 0.05, 0.07],
    "xgb__max_depth": [3, 4, 5, 6],
    "xgb__min_child_weight": [1, 3, 5, 7],
    "xgb__subsample": [0.7, 0.8, 0.9, 1.0],
    "xgb__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "xgb__reg_alpha": [0, 0.01, 0.05, 0.1, 0.5],
    "xgb__reg_lambda": [0.5, 1.0, 1.5, 2.0],
}

search_best_parameters = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=xgb_parameters_grid,
    scoring="neg_mean_absolute_error",
    n_iter=60,
    cv=3,
    n_jobs=1,
    verbose=2,
    random_state=2022,
)

start_time = time.time()
search_best_parameters.fit(X_train, y_train)
searching_time = time.time() - start_time

print("searching time:", searching_time)
print("best params:", search_best_parameters.best_params_)
print("best cv score:", search_best_parameters.best_score_)
print("train score:", search_best_parameters.score(X_train, y_train))
print("test score:", search_best_parameters.score(X_test, y_test))

jl.dump(search_best_parameters.best_params_, BEST_PARAMETERS_1_PATH)
print(f"Saved best params 1: {BEST_PARAMETERS_1_PATH}")
