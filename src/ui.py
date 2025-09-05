import streamlit as st
from rag import load_rag

st.set_page_config(page_title="SBI Health Insurance Assistant", layout="wide")

st.title("Assistant ChatBot")

# Load RAG pipeline once
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = load_rag()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Type your question about SBI Health Insurance..."):
    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Add to history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate response
    with st.spinner("Thinking..."):
        try:
            response = st.session_state.qa_chain.invoke({"query": prompt})
            answer = response["result"]
        except Exception as e:
            answer = f"Error: {str(e)}"

    # Show assistant message
    with st.chat_message("assistant"):
        st.markdown(answer)

    # Add to history
    st.session_state.messages.append({"role": "assistant", "content": answer})
