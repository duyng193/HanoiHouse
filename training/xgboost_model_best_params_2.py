import os
import sys
import time

import category_encoders as ce
import joblib as jl
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from feature_adder import FeatureAdder


DATASET_PATH = "data/cleaned_dataset_3.csv"
BEST_PARAMETERS_1_PATH = "results/xgboost_best_parameters_1.joblib"
BEST_PARAMETERS_2_PATH = "results/xgboost_best_parameters_2.joblib"


def neighborhood(value, step, min_value=None, max_value=None, cast=None):
    values = [value - step, value, value + step]
    if min_value is not None:
        values = [max(min_value, item) for item in values]
    if max_value is not None:
        values = [min(max_value, item) for item in values]
    if cast is not None:
        values = [cast(item) for item in values]
    return sorted(set(values))


best_parameters = jl.load(BEST_PARAMETERS_1_PATH)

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
    "xgb__n_estimators": neighborhood(
        best_parameters["xgb__n_estimators"], 100, min_value=100, cast=int
    ),
    "xgb__learning_rate": neighborhood(
        best_parameters["xgb__learning_rate"], 0.01, min_value=0.01, max_value=0.2
    ),
    "xgb__max_depth": neighborhood(
        best_parameters["xgb__max_depth"], 1, min_value=2, max_value=8, cast=int
    ),
    "xgb__min_child_weight": neighborhood(
        best_parameters["xgb__min_child_weight"], 1, min_value=1, cast=int
    ),
    "xgb__subsample": [best_parameters["xgb__subsample"]],
    "xgb__colsample_bytree": [best_parameters["xgb__colsample_bytree"]],
    "xgb__reg_alpha": [best_parameters["xgb__reg_alpha"]],
    "xgb__reg_lambda": [best_parameters["xgb__reg_lambda"]],
}

search_best_parameters = GridSearchCV(
    estimator=pipeline,
    param_grid=xgb_parameters_grid,
    scoring="neg_mean_absolute_error",
    cv=3,
    n_jobs=1,
    verbose=2,
)

start_time = time.time()
search_best_parameters.fit(X_train, y_train)
searching_time = time.time() - start_time

print("searching time:", searching_time)
print("best params 2:", search_best_parameters.best_params_)
print("best cv score 2:", search_best_parameters.best_score_)
print("train score 2:", search_best_parameters.score(X_train, y_train))
print("test score 2:", search_best_parameters.score(X_test, y_test))

jl.dump(search_best_parameters.best_params_, BEST_PARAMETERS_2_PATH)
print(f"Saved best params 2: {BEST_PARAMETERS_2_PATH}")
