"""Simple Streamlit chat UI for the Secure HR RAG API."""

import os

import httpx
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000/chat")

st.set_page_config(page_title="HR Policy Chat", page_icon="💬")
st.title("HR Policy Chatbot")
st.caption("Ask a question about the HR handbook.")

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()

# Show the conversation saved in this browser session.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    section = source.get("section_path") or "HR handbook"
                    page = source.get("page") or "page not provided"
                    st.write(f"- {section} — p. {page}")

question = st.chat_input("Type your HR question")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Checking the HR handbook..."):
            try:
                response = httpx.post(API_URL, json={"question": question}, timeout=60)
                response.raise_for_status()
                result = response.json()
                answer = result.get("answer", "No answer was returned.")
                sources = result.get("sources", [])
                st.markdown(answer)
                if sources:
                    with st.expander("Sources"):
                        for source in sources:
                            section = source.get("section_path") or "HR handbook"
                            page = source.get("page") or "page not provided"
                            st.write(f"- {section} — p. {page}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except httpx.HTTPError:
                error = "Could not reach the HR answer service. Please try again later."
                st.error(error)
                st.session_state.messages.append({"role": "assistant", "content": error})
