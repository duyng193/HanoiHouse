import os
import sys

import joblib as jl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

DATASET_PATH = os.path.join(ROOT_DIR, "data", "cleaned_dataset_3.csv")
MODEL_PATHS = {
    "Linear Regression": os.path.join(ROOT_DIR, "results", "linear_regression.joblib"),
    "Random Forest": os.path.join(ROOT_DIR, "results", "random_forest.joblib"),
    "XGBoost": os.path.join(ROOT_DIR, "results", "xgboost.joblib"),
}


pd.set_option("display.max_colwidth", 120)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)


def calculate_score(actual, predict, model_name):
    mae = mean_absolute_error(actual, predict)
    mse = mean_squared_error(actual, predict)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predict)
    mape = np.mean(100 * np.abs(actual - predict) / actual)
    print(f"=== Model {model_name} ===")
    print(f"R2      : {r2:.6f}")
    print(f"MSE     : {mse:.6f}")
    print(f"RMSE    : {rmse:.6f}")
    print(f"MAE     : {mae:.6f}")
    print(f"MAPE    : {mape:.6f}")


def load_models():
    missing = [name for name, path in MODEL_PATHS.items() if not os.path.exists(path)]
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(
            f"Chua co model: {missing_text}. Hay chay cac file train tuong ung truoc."
        )
    return {name: jl.load(path) for name, path in MODEL_PATHS.items()}


data = pd.read_csv(DATASET_PATH)

X = data.iloc[:, 0:-1]
y = data.iloc[:, -1]
X = X.drop(columns=["dia_chi"], errors="ignore")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.1,
    shuffle=True,
    random_state=42,
)

models = load_models()

predictions = {}
residuals = {}
trend_lines = {}
for model_name, model in models.items():
    if "rf" in model.named_steps:
        model.named_steps["rf"].set_params(n_jobs=1)
    if "xgb" in model.named_steps:
        model.named_steps["xgb"].set_params(n_jobs=1)

    y_pred = model.predict(X_test)
    predictions[model_name] = y_pred
    residuals[model_name] = y_test - y_pred
    calculate_score(y_test, y_pred, model_name)


# Feature importance cua model chinh XGBoost
xgb_pipeline = models["XGBoost"]
xgb_model = xgb_pipeline.named_steps["xgb"]
preprocessor = xgb_pipeline.named_steps["preprocessor"]

try:
    feature_names_transformed = preprocessor.get_feature_names_out()
except Exception:
    feature_names_transformed = X_train.columns
feature_names_clean = [name.split("__")[-1] for name in feature_names_transformed]

feat_imp_df = pd.DataFrame(
    {
        "feature": feature_names_clean,
        "importance": xgb_model.feature_importances_,
    }
)
top_features = feat_imp_df.sort_values(by="importance", ascending=False).head(10)
print("=== Top 10 feature importance - XGBoost ===")
print(top_features)


# --- Bieu do actual vs predict ---
_, axes = plt.subplots(1, 3, figsize=(15, 5))
font_size = 13
x_line = np.linspace(y_test.min(), y_test.max(), 100).reshape(-1, 1)

for ax, (model_name, y_pred) in zip(axes, predictions.items()):
    y_test_reshaped = y_test.values.reshape(-1, 1)
    y_pred_reshaped = y_pred.reshape(-1, 1)

    trend_line = LinearRegression()
    trend_line.fit(y_test_reshaped, y_pred_reshaped)
    y_line = trend_line.predict(x_line)
    trend_lines[model_name] = trend_line

    ax.set_title(model_name, fontsize=font_size)
    ax.scatter(y_test, y_pred, s=15, color="red")
    ax.plot(x_line, y_line, color="blue", label="duong hoi quy")
    ax.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        color="green",
        linestyle="--",
        label="du doan hoan hao",
    )
    ax.set_xlabel("Gia nha thuc te (trieu/m2)", fontsize=font_size)
    ax.set_ylabel("Gia nha du doan (trieu/m2)", fontsize=font_size)
    ax.grid(True)
    ax.legend(loc="upper left")

plt.tight_layout()
plt.show()


# --- slope va intercept ---
for model_name, trend_line in trend_lines.items():
    slope = trend_line.coef_[0][0]
    intercept = trend_line.intercept_[0]
    print(f"{model_name:18}: slope: {slope:.4f} intercept: {intercept:.4f}")


# --- Bieu do predict vs residual ---
_, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (model_name, y_pred) in zip(axes, predictions.items()):
    ax.scatter(y_pred, residuals[model_name])
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Du doan (trieu/m2)", fontsize=font_size)
    ax.set_ylabel("Residual (trieu/m2)", fontsize=font_size)
    ax.set_title(model_name, fontsize=font_size)
    ax.grid(True)

plt.tight_layout()
plt.show()


# --- Histogram sai so ---
_, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (model_name, residual) in zip(axes, residuals.items()):
    ax.hist(residual, bins=32, color="turquoise", edgecolor="darkblue")
    ax.set_xlabel("Residual (trieu/m2)", fontsize=font_size)
    ax.set_ylabel("So luong", fontsize=font_size)
    ax.set_title(model_name, fontsize=font_size)
    ax.grid(True)

plt.tight_layout()
plt.show()


# --- Du doan mau ---
X_test_part = X_test.sample(n=5, random_state=13122004)
y_test_part = y_test.loc[X_test_part.index]
print("=== 5 mau test ===")
print(X_test_part)
print(y_test_part)
for model_name, model in models.items():
    y_pred_part = model.predict(X_test_part)
    print(f"{model_name}: {y_pred_part}")
