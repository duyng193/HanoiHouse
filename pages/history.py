import os

import pandas as pd
import streamlit as st


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HISTORY_PATH = os.path.join(ROOT_DIR, "data", "predict_history.csv")

COLUMN_LABELS = {
    "thoi_gian": "Thời gian dự đoán",
    "dia_chi": "Địa chỉ nhà",
    "mo_hinh": "Mô hình",
    "xa": "Xã",
    "huyen": "Huyện",
    "loai_hinh_nha_o": "Loại hình nhà ở",
    "giay_to_phap_ly": "Giấy tờ pháp lý",
    "so_tang": "Số tầng",
    "so_phong_ngu": "Số phòng ngủ",
    "dien_tich": "Diện tích (m2)",
    "chieu_dai": "Chiều dài (m)",
    "chieu_rong": "Chiều rộng (m)",
    "ma_hoa_dia_chi": "Mã hóa địa chỉ",
    "gia_nha": "Giá nhà dự đoán (triệu/m2)",
}

COLUMN_ORDER = [
    "thoi_gian",
    "dia_chi",
    "mo_hinh",
    "xa",
    "huyen",
    "loai_hinh_nha_o",
    "giay_to_phap_ly",
    "so_tang",
    "so_phong_ngu",
    "dien_tich",
    "chieu_dai",
    "chieu_rong",
    "ma_hoa_dia_chi",
    "gia_nha",
]


def load_history():
    if not os.path.exists(HISTORY_PATH):
        return None
    try:
        history = pd.read_csv(HISTORY_PATH)
    except Exception as exc:
        st.error(f"Không đọc được dữ liệu lịch sử: {exc}")
        return None

    if "mo_hinh" not in history.columns:
        history.insert(2, "mo_hinh", "Không xác định")
    return history


def format_history(history):
    ordered_columns = [col for col in COLUMN_ORDER if col in history.columns]
    extra_columns = [col for col in history.columns if col not in ordered_columns]
    history_display = history[ordered_columns + extra_columns].copy()
    return history_display.rename(columns=COLUMN_LABELS)


def clear_history():
    if not os.path.exists(HISTORY_PATH):
        st.info("Không có lịch sử để xóa.")
        return

    try:
        os.remove(HISTORY_PATH)
        st.success("Đã xóa lịch sử.")
    except Exception as exc:
        st.error(f"Không thể xóa: {exc}")


st.set_page_config(layout="wide")
st.title("LỊCH SỬ DỰ ĐOÁN GIÁ NHÀ")

history = load_history()

if history is None or history.empty:
    st.info("Chưa có lịch sử dự đoán.")
else:
    st.subheader("Dữ liệu lịch sử")
    st.dataframe(format_history(history), use_container_width=True)

    st.download_button(
        label="Tải xuống CSV",
        data=history.to_csv(index=False).encode("utf-8-sig"),
        file_name="predict_history.csv",
        mime="text/csv",
    )

st.divider()

if st.button("Xóa toàn bộ lịch sử", type="primary"):
    clear_history()
