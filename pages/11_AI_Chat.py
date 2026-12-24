import streamlit as st
from Utils.chat import continue_chat, render_message, reset_chat_history


st.title("💬 Поговорим о ваших данных?")
st.markdown("---")

if st.button("🗑 Очистить чат"):
    reset_chat_history()
    st.success("Чат очищен.")

st.session_state.setdefault("chat_history", [])

# 1. Рендерим историю (скрываем system и внутренние контекстные сообщения)
for msg in st.session_state.chat_history:
    role = msg.get("role")
    if role == "system" or msg.get("hidden"):
        continue
    content = msg.get("content") or msg.get("text", "")
    render_message(content, role)

# 2. Ввод нового сообщения
if question := st.chat_input("Напишите свой вопрос…"):
    render_message(question, "user")

    with st.spinner("⏳ ИИ думает..."):
        answer = continue_chat(question)

    render_message(answer, "assistant")
