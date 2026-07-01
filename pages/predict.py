import os
from datetime import datetime

import joblib
import pandas as pd
import requests
import streamlit as st


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_PATH = os.path.join(ROOT_DIR, "data", "cleaned_dataset_3.csv")
MODEL_PATHS = {
    "XGBoost": os.path.join(ROOT_DIR, "results", "xgboost.joblib"),
    "Random Forest": os.path.join(ROOT_DIR, "results", "random_forest.joblib"),
    "Linear Regression": os.path.join(ROOT_DIR, "results", "linear_regression.joblib"),
}
HISTORY_PATH = os.path.join(ROOT_DIR, "data", "predict_history.csv")
API_KEY = "gGOe1lpV33VWBjM06DKaVwcMfMwPcZgaZJuNd0sy"


@st.cache_data
def load_lookup_data():
    df = pd.read_csv(DATASET_PATH)
    huyen_xa = (
        df.groupby("huyen")["xa"]
        .apply(lambda series: sorted(series.dropna().unique().tolist()))
        .sort_index()
        .to_dict()
    )
    geocoding_plan = df.groupby(["xa", "huyen"], as_index=False)[["vi_do", "kinh_do"]].mean()
    geocoding_plan["dia_chi"] = geocoding_plan["xa"] + ", " + geocoding_plan["huyen"] + ", Hà Nội"
    loai_options = sorted(df["loai_hinh_nha_o"].dropna().unique().tolist())
    giay_to_options = sorted(df["giay_to_phap_ly"].dropna().unique().tolist())
    return huyen_xa, geocoding_plan, loai_options, giay_to_options


@st.cache_resource
def load_model(model_name):
    model = joblib.load(MODEL_PATHS[model_name])
    if "lr" in model.named_steps:
        model.named_steps["lr"].set_params(n_jobs=1)
    if "rf" in model.named_steps:
        model.named_steps["rf"].set_params(n_jobs=1)
    if "xgb" in model.named_steps:
        model.named_steps["xgb"].set_params(n_jobs=1)
    return model


def fallback_coordinates(geocoding_plan, huyen, xa):
    address = f"{xa}, {huyen}, Hà Nội"
    ss = geocoding_plan.loc[geocoding_plan["dia_chi"] == address]
    if not ss.empty:
        return float(ss["vi_do"].values[0]), float(ss["kinh_do"].values[0])
    return 21.0279, 105.8523


@st.cache_data
def geocoding(dia_chi, huyen, xa):
    full_address = f"{dia_chi}, {xa}, {huyen}, Hà Nội"
    url = "https://rsapi.goong.io/Geocode"
    params = {"address": full_address, "api_key": API_KEY}

    try:
        res = requests.get(url, params=params, timeout=5)
        data = res.json()
        if data.get("status") == "OK" and data.get("results"):
            loc = data["results"][0]["geometry"]["location"]
            return loc["lat"], loc["lng"], True
    except Exception:
        pass

    return None, None, False


st.set_page_config(layout="wide")
st.title("DỰ ĐOÁN GIÁ NHÀ")
st.caption("Nhập thông tin về ngôi nhà, chọn mô hình và dự đoán giá bán.")

huyen_xa, geocoding_plan, loai_options, giay_to_options = load_lookup_data()

if "huyen" not in st.session_state:
    st.session_state.huyen = list(huyen_xa.keys())[0]
if "xa" not in st.session_state:
    st.session_state.xa = huyen_xa[st.session_state.huyen][0]

st.divider()

col1, col2 = st.columns(2)
with col1:
    selected_model = st.selectbox("Mô hình dự đoán", options=list(MODEL_PATHS.keys()), index=0)
    dien_tich = st.number_input("Diện tích (m2)", min_value=1.0, max_value=1000000.0, value=40.0)
    chieu_dai = st.number_input("Chiều dài (m)", min_value=1.0, max_value=1000.0, value=10.0)
    chieu_rong = st.number_input("Chiều rộng (m)", min_value=1.0, max_value=1000.0, value=4.0)
    so_tang = st.number_input("Số tầng", min_value=1, max_value=1000, value=4)
    so_phong_ngu = st.number_input("Số phòng ngủ", min_value=1, max_value=1000, value=4)

with col2:
    loai_hinh_nha_o = st.selectbox("Loại hình nhà ở", options=loai_options, index=0)
    giay_to_phap_ly = st.selectbox("Giấy tờ pháp lý", options=giay_to_options, index=0)
    huyen = st.selectbox("Quận/Huyện", list(huyen_xa.keys()), index=list(huyen_xa.keys()).index(st.session_state.huyen))
    st.session_state.huyen = huyen
    xa = st.selectbox("Phường/Xã/Thị trấn", huyen_xa[st.session_state.huyen])
    st.session_state.xa = xa
    dia_chi = st.text_input("Địa chỉ tùy chọn", value="")

if st.button("Dự đoán giá nhà", type="primary"):
    if chieu_dai < chieu_rong:
        st.error("Dữ liệu không hợp lệ: chiều dài phải lớn hơn hoặc bằng chiều rộng.")
    else:
        is_successful_connection = False
        if dia_chi.strip():
            vi_do, kinh_do, is_successful_connection = geocoding(dia_chi, huyen, xa)
            if vi_do is None or kinh_do is None:
                vi_do, kinh_do = fallback_coordinates(geocoding_plan, huyen, xa)
        else:
            vi_do, kinh_do = fallback_coordinates(geocoding_plan, huyen, xa)

        current_time = datetime.now()
        feature = pd.DataFrame(
            {
                "ngay": int(current_time.day),
                "thang": int(current_time.month),
                "nam": int(current_time.year),
                "xa": xa,
                "huyen": huyen,
                "vi_do": float(vi_do),
                "kinh_do": float(kinh_do),
                "loai_hinh_nha_o": loai_hinh_nha_o,
                "giay_to_phap_ly": giay_to_phap_ly,
                "so_tang": int(so_tang),
                "so_phong_ngu": int(so_phong_ngu),
                "dien_tich": float(dien_tich),
                "chieu_dai": float(chieu_dai),
                "chieu_rong": float(chieu_rong),
            },
            index=[0],
        )

        model = load_model(selected_model)
        gia_nha = model.predict(feature)
        st.success(f"Giá nhà dự đoán ({selected_model}): {gia_nha[0]:.2f} triệu/m2.")

        coordinate_df = pd.DataFrame({"lat": [float(vi_do)], "lon": [float(kinh_do)]})
        st.map(coordinate_df)

        history = feature.drop(columns=["ngay", "thang", "nam", "vi_do", "kinh_do"])
        history.insert(0, "thoi_gian", datetime.now().strftime("%H:%M:%S %d-%m-%Y"))
        history.insert(1, "dia_chi", dia_chi if dia_chi.strip() else "-")
        history.insert(2, "mo_hinh", selected_model)
        history["ma_hoa_dia_chi"] = "Goong Maps API" if is_successful_connection else "Dữ liệu dự phòng"
        history["gia_nha"] = float(gia_nha[0])
        history.to_csv(
            HISTORY_PATH,
            mode="a",
            header=not os.path.exists(HISTORY_PATH),
            encoding="utf-8-sig",
            index=False,
        )

st.info("Kết quả chỉ mang tính tham khảo.")
