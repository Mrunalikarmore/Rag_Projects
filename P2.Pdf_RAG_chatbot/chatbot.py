
try:
    import streamlit as st  # type: ignore[import-not-found]
except ModuleNotFoundError as exc:
    raise RuntimeError("Streamlit is not installed. Run: pip install streamlit") from exc

import ollama

# 1. Page settings
st.set_page_config(page_title="My AI Chatbot")

# 2. Display heading
st.title("🤖 My Local AI Chatbot")

# 3. Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

# 5. Take user input
question = st.chat_input("Ask something...")

# 6. Generate answer
if question:

    # Save user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    # Ask Ollama
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = ollama.chat(
                model="qwen2.5:0.5b ",
                messages=st.session_state.messages
            )

            answer = response["message"]["content"]

            st.write(answer)

    # Save AI response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
