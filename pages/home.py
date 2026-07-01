import base64
import os

import streamlit as st


st.set_page_config(layout="wide")

img_path = os.path.join(os.path.dirname(__file__), "..", "assets", "background1.png")
if os.path.exists(img_path):
    with open(img_path, "rb") as f:
        img_bytes = f.read()
    encoded = base64.b64encode(img_bytes).decode()
    background_style = (
        f"background: url(data:image/png;base64,{encoded}); "
        "background-size: cover; background-position: center;"
    )
else:
    background_style = "background: #83c2ea;" #'#83c2ea'

st.markdown(
    f"""
    <div style="{background_style} padding: 2rem; border-radius: 15px;">
        <h2 style="color: white; font-size: 60px;">DỰ ĐOÁN GIÁ NHÀ HÀ NỘI</h2>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
st.info(
    "Ứng dụng hỗ trợ phân tích dữ liệu giá nhà và dự đoán giá nhà tại Hà Nội "
    "bằng mô hình XGBoost."
)

with st.form(key="infor"):
    st.header("Dữ liệu")
    st.write("- Tải tệp CSV để xem nhanh dữ liệu, thống kê mô tả và biểu đồ.")
    st.write("- Hỗ trợ các biểu đồ đơn biến, đa biến và bản đồ nếu có dữ liệu phù hợp.")

    st.header("Dự đoán giá nhà")
    st.write("- Nhập thông số căn nhà và nhấn nút dự đoán để xem giá tham khảo.")
    st.write("- Lưu lịch sử dự đoán để xem lại và tải xuống CSV.")

    st.divider()

    submitted = st.form_submit_button("Dự đoán giá nhà ngay", type="primary")
    if submitted:
        st.switch_page("pages/predict.py")
