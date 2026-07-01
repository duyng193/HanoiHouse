import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.preprocess import preprocess


DATASET_PATH = os.path.join(ROOT_DIR, "data", "cleaned_dataset_2.csv")

COLUMN_NAMES = {
    # "ngay": "Ngày",
    # "thang": "Tháng",
    # "nam": "Năm",
    "dia_chi": "Địa chỉ",
    "xa": "Xã",
    "huyen": "Huyện",
    "vi_do": "Vĩ độ",
    "kinh_do": "Kinh độ",
    "loai_hinh_nha_o": "Loại hình nhà ở",
    "giay_to_phap_ly": "Giấy tờ pháp lý",
    "so_tang": "Số tầng",
    "so_phong_ngu": "Số phòng ngủ",
    "dien_tich": "Diện tích",
    "chieu_dai": "Chiều dài",
    "chieu_rong": "Chiều rộng",
    "gia_nha": "Giá nhà",
}


def display_name(column):
    return COLUMN_NAMES.get(column, column)


@st.cache_data
def load_default_dataset():
    return pd.read_csv(DATASET_PATH)


st.set_page_config(layout="wide")
st.title("DỮ LIỆU THỐNG KÊ")
st.caption("Tải lên tệp CSV để xem nhanh dữ liệu, thống kê mô tả và biểu đồ.")

uploaded = st.file_uploader("Chọn tệp CSV", type=["csv"])
if uploaded is not None:
    df = preprocess(pd.read_csv(uploaded))
else:
    df = load_default_dataset()

if df.empty:
    st.warning("Tập dữ liệu rỗng.")
    st.stop()

st.subheader("Xem nhanh dữ liệu")
df_display = df.rename(columns={column: display_name(column) for column in df.columns})
st.dataframe(df_display.head(20), use_container_width=True)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols_display = [display_name(column) for column in numeric_cols]

if numeric_cols:
    st.subheader("Thống kê mô tả")
    desc = df[numeric_cols].describe().T
    desc["median"] = df[numeric_cols].median()
    desc.index = numeric_cols_display
    st.dataframe(desc, use_container_width=True)

st.subheader("Biểu đồ đơn biến")

with st.expander("Biểu đồ cho cột số", expanded=False):
    for col in numeric_cols:
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=[f"Histogram {display_name(col)}", f"Boxplot {display_name(col)}"],
        )
        fig.add_trace(go.Histogram(x=df[col], nbinsx=32, marker_color="skyblue", name="Histogram"), row=1, col=1)
        fig.add_trace(go.Box(y=df[col], marker_color="lightblue", name="Boxplot"), row=1, col=2)
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

categorical_cols = [column for column in ["huyen", "loai_hinh_nha_o"] if column in df.columns]
with st.expander("Biểu đồ cho cột phân loại", expanded=False):
    for col in categorical_cols:
        counts = df[col].value_counts()

        fig_bar = px.bar(
            x=counts.index,
            y=counts.values,
            labels={"x": display_name(col), "y": "Số lượng"},
            title=f"Số lượng căn nhà theo {display_name(col)}",
            text=counts.values,
        )
        fig_bar.update_traces(marker_color="gold", marker_line_color="red", marker_line_width=1)
        st.plotly_chart(fig_bar, use_container_width=True)

        fig_pie = px.pie(df, names=col, title=f"Tỉ lệ căn nhà theo {display_name(col)}")
        st.plotly_chart(fig_pie, use_container_width=True)

st.subheader("Biểu đồ đa biến")

with st.expander("Tương quan biến số và giá nhà", expanded=False):
    if numeric_cols:
        corr = df[numeric_cols].corr()
        fig_heatmap = go.Figure(
            data=go.Heatmap(
                z=corr.values,
                x=[display_name(column) for column in numeric_cols],
                y=[display_name(column) for column in numeric_cols],
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
                text=np.around(corr.values, 2),
                hoverinfo="text",
            )
        )
        fig_heatmap.update_layout(title="Mức độ tương quan các đặc trưng số", height=400)
        st.plotly_chart(fig_heatmap, use_container_width=True)

with st.expander("Tương quan biến phân loại và giá nhà", expanded=False):
    if "gia_nha" in df.columns:
        for col in categorical_cols:
            subdf = df.groupby(col)["gia_nha"].mean().reset_index()
            subdf = subdf.sort_values("gia_nha", ascending=False)
            fig_cat = px.bar(
                subdf,
                x="gia_nha",
                y=col,
                orientation="h",
                labels={"gia_nha": "Giá nhà trung bình (triệu/m2)", col: display_name(col)},
                title=f"Giá bán nhà trung bình theo {display_name(col)}",
                color="gia_nha",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig_cat, use_container_width=True)

with st.expander("Bản đồ giá nhà", expanded=False):
    if {"vi_do", "kinh_do", "gia_nha"}.issubset(df.columns):
        map_sample = df.sample(n=min(len(df), 3000), random_state=42)
        fig_map = px.scatter_map(
            map_sample,
            lat="vi_do",
            lon="kinh_do",
            color="gia_nha",
            size="gia_nha",
            hover_name="huyen",
            color_continuous_scale="Greens",
            zoom=10,
            center={"lat": 21.03, "lon": 105.83},
            title="Bản đồ giá nhà Hà Nội",
            height=650,
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("Dữ liệu chưa có cột vĩ độ, kinh độ để hiển thị bản đồ.")
