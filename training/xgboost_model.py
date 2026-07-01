import pandas as pd
import joblib as jl
import category_encoders as ce
import time
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from feature_adder import FeatureAdder

DATASET_PATH = 'data/cleaned_dataset_3.csv'
BEST_PARAMETERS_1_PATH = 'results/xgboost_best_parameters_1.joblib'
BEST_PARAMETERS_2_PATH = 'results/xgboost_best_parameters_2.joblib'
MODEL_PATH = 'results/xgboost.joblib'

# --- Đọc dữ liệu ---
df = pd.read_csv(DATASET_PATH)

X = df.iloc[:, 0:-1]
y = df.iloc[:, -1]

# Xóa đi 'dia_chi'
X = X.drop(columns=['dia_chi'], errors='ignore')

# --- Chia dữ liệu thành train/test (90/10) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.1,
    shuffle=True,
    random_state=42
)

# --- Gọi best params ---
xgb_parameters = {
    'objective': 'reg:squarederror',
    'n_estimators': 700,
    'learning_rate': 0.04,
    'max_depth': 4,
    'min_child_weight': 3,
    'subsample': 0.85,
    'colsample_bytree': 0.85,
    'reg_alpha': 0.05,
    'reg_lambda': 1.0,
    'random_state': 42,
    'n_jobs': 1,
    'tree_method': 'hist',
}

if os.path.exists(BEST_PARAMETERS_2_PATH):
    best_parameters = jl.load(BEST_PARAMETERS_2_PATH)
    xgb_parameters.update({key.replace('xgb__', ''): value for key, value in best_parameters.items()})
elif os.path.exists(BEST_PARAMETERS_1_PATH):
    best_parameters = jl.load(BEST_PARAMETERS_1_PATH)
    xgb_parameters.update({key.replace('xgb__', ''): value for key, value in best_parameters.items()})

print(xgb_parameters)

# --- Pipeline ---
cat_cols = sorted(X.select_dtypes(include='object').columns.tolist())
num_cols = sorted(X.select_dtypes(include='number').columns.tolist())

preprocessor = ColumnTransformer([
    ('cat', ce.TargetEncoder(cols=cat_cols, smoothing=1000), cat_cols),
], remainder='passthrough')

pipeline = Pipeline([
    ('add_features', FeatureAdder()),
    ('preprocessor', preprocessor),
    ('xgb', XGBRegressor(**xgb_parameters))
])

# Huấn luyện mô hình
start_time = time.time()
pipeline.fit(X_train, y_train)
training_time = time.time() - start_time

# Lưu lại mô hình
jl.dump(pipeline, MODEL_PATH)

print(f'Training time: {training_time:.6f}s')
