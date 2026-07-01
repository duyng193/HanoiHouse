import streamlit as st


home = st.Page("pages/home.py", title="Trang chủ", icon=":material/home:")
dataset = st.Page("pages/dataset.py", title="Dữ liệu thống kê", icon=":material/bar_chart:")
predict = st.Page("pages/predict.py", title="Dự đoán giá nhà", icon=":material/edit:")
ai_assistant = st.Page("pages/ai_assistant.py", title="Trợ lý AI", icon=":material/smart_toy:")
history = st.Page("pages/history.py", title="Lịch sử dự đoán", icon=":material/history:")

nav = st.navigation([home, dataset, predict, ai_assistant, history])
nav.run()
