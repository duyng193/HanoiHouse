import os

import requests
import streamlit as st

#AIzaSyAEnyuMct098Yy6p2Vq_4Z9MYxeYmMW5zU
DEFAULT_GOOGLE_API_KEY = "AIzaSyBGvCWcfbzw-XD74N2McpDV0Z7GaMA0be8"
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

SUGGESTED_QUESTIONS = [
    "Những yếu tố nào ảnh hưởng nhiều nhất đến giá nhà Hà Nội?",
    "Nhà trong ngõ và nhà mặt phố thường chênh giá như thế nào?",
    "Diện tích và số tầng ảnh hưởng đến giá nhà ra sao?",
    "Vị trí quận, huyện ảnh hưởng thế nào đến giá nhà?",
    "Giấy tờ pháp lý có làm giá nhà thay đổi nhiều không?",
    "Khi xem giá dự đoán, tôi nên lưu ý điều gì?",
]


def get_google_api_key():
    env_key = os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key

    try:
        return st.secrets.get("GOOGLE_API_KEY", DEFAULT_GOOGLE_API_KEY)
    except Exception:
        return DEFAULT_GOOGLE_API_KEY


def build_contents(messages):
    contents = []
    for message in messages:
        role = "model" if message["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": message["content"]}]})
    return contents


def call_gemini(messages):
    api_key = get_google_api_key()
    payload = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "Bạn là trợ lý AI cho ứng dụng dự đoán giá nhà Hà Nội. "
                        "Trả lời ngắn gọn, ưu tiên tiếng Việt có dấu, giải thích dễ hiểu "
                        "về các yếu tố ảnh hưởng đến giá nhà, cách nhập thông tin căn nhà "
                        "và cách hiểu giá dự đoán. Nếu người dùng hỏi ngoài phạm vi giá nhà, "
                        "hãy hướng họ quay lại nội dung liên quan đến giá nhà và không tự bịa số liệu."
                    )
                }
            ]
        },
        "contents": build_contents(messages),
        "generationConfig": {
            "temperature": 0.4,
            "topP": 0.9,
            "maxOutputTokens": 1024,
        },
    }

    response = requests.post(
        GEMINI_URL,
        headers={"x-goog-api-key": api_key},
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    parts = data["candidates"][0]["content"].get("parts", [])
    return "\n".join(part.get("text", "") for part in parts).strip()


def ask_question(question):
    st.session_state.pending_ai_prompt = question


st.set_page_config(layout="wide")
st.title("TRỢ LÝ AI")
st.caption("Hỏi đáp về dữ liệu giá nhà và cách diễn giải kết quả dự đoán.")

if "ai_messages" not in st.session_state:
    st.session_state.ai_messages = [
        {
            "role": "assistant",
            "content": "Xin chào, tôi có thể hỗ trợ bạn về dữ liệu và dự đoán giá nhà.",
        }
    ]

if "pending_ai_prompt" not in st.session_state:
    st.session_state.pending_ai_prompt = None

st.subheader("Câu hỏi gợi ý")
cols = st.columns(2)
for index, question in enumerate(SUGGESTED_QUESTIONS):
    with cols[index % 2]:
        st.button(
            question,
            key=f"suggested_question_{index}",
            use_container_width=True,
            on_click=ask_question,
            args=(question,),
        )

st.divider()

for message in st.session_state.ai_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Nhập câu hỏi của bạn")
if st.session_state.pending_ai_prompt:
    prompt = st.session_state.pending_ai_prompt
    st.session_state.pending_ai_prompt = None

if prompt:
    st.session_state.ai_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Đang trả lời..."):
            try:
                answer = call_gemini(st.session_state.ai_messages)
            except requests.HTTPError as exc:
                answer = f"Lỗi Gemini API: {exc.response.status_code} - {exc.response.text}"
            except Exception as exc:
                answer = f"Không gọi được trợ lý AI: {exc}"
            st.markdown(answer)

    st.session_state.ai_messages.append({"role": "assistant", "content": answer})

if st.button("Xóa lịch sử chat"):
    st.session_state.ai_messages = [
        {
            "role": "assistant",
            "content": "Xin chào, tôi có thể hỗ trợ bạn về dữ liệu và dự đoán giá nhà.",
        }
    ]
    st.session_state.pending_ai_prompt = None
    st.rerun()
