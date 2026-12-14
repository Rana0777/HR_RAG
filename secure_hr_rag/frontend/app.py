"""Streamlit chat UI for the Secure HR RAG API."""

import os

import httpx
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000/chat")
SUGGESTIONS = [
    "How much paid leave can I take?",
    "What does the handbook say about remote work?",
    "How do I report a workplace concern?",
]

st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #f3f2f8;
        --muted: #a9a8b9;
        --panel: #171725;
        --line: rgba(255, 255, 255, .09);
        --accent: #b7a4ff;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 52% -12%, rgba(125, 93, 222, .22), transparent 42%),
            #0d0d14;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 900px;
        padding-top: 2.2rem;
        padding-bottom: 7rem;
    }
    [data-testid="stSidebar"] {
        background: #11111a;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        margin: .6rem 0 2.3rem;
    }
    .brand-icon {
        width: 42px;
        height: 42px;
        display: grid;
        place-items: center;
        border-radius: 14px;
        color: #15111f;
        background: linear-gradient(135deg, #d8ccff, #a991ff);
        font-size: 21px;
    }
    .brand-name { color: var(--ink); font-weight: 700; font-size: 16px; }
    .brand-sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
    .eyebrow {
        color: var(--accent);
        font-size: 12px;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin-bottom: .65rem;
    }
    .hero-title {
        color: var(--ink);
        font-size: clamp(2.2rem, 5vw, 3.35rem);
        line-height: 1.08;
        letter-spacing: -.045em;
        font-weight: 750;
        margin: 0 0 .75rem;
    }
    .hero-copy {
        color: var(--muted);
        font-size: 1.05rem;
        line-height: 1.65;
        max-width: 640px;
        margin-bottom: 2rem;
    }
    .section-label {
        color: #d5d3e2;
        font-size: .86rem;
        font-weight: 650;
        margin: .3rem 0 .65rem;
    }
    div[data-testid="stButton"] button {
        min-height: 74px;
        white-space: normal;
        text-align: left;
        border: 1px solid var(--line);
        border-radius: 16px;
        color: #e7e4f2;
        background: rgba(255, 255, 255, .035);
        transition: border-color .15s ease, background .15s ease, transform .15s ease;
    }
    div[data-testid="stButton"] button:hover {
        border-color: rgba(183, 164, 255, .62);
        background: rgba(183, 164, 255, .09);
        transform: translateY(-1px);
    }
    div[data-testid="stChatMessage"] {
        border: 1px solid var(--line);
        border-radius: 18px;
        background: rgba(255, 255, 255, .035);
        padding: 1rem 1.15rem;
        margin-bottom: .85rem;
    }
    [data-testid="stChatInput"] {
        border-color: rgba(183, 164, 255, .45) !important;
        border-radius: 18px !important;
        background: #171725 !important;
    }
    [data-testid="stChatInput"] textarea { color: var(--ink) !important; }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 13px;
        background: rgba(255, 255, 255, .025);
    }
    .note {
        color: #858496;
        font-size: 12px;
        line-height: 1.55;
        margin-top: 1rem;
    }
    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] { padding-top: 1rem; }
        .hero-copy { font-size: .97rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">✦</div>
            <div>
                <div class="brand-name">HR Policy Assistant</div>
                <div class="brand-sub">Secure HR RAG · handbook chat</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Your handbook, made easier")
    st.write("Ask a question in plain language. Answers use the available HR handbook and show their sources.")
    st.divider()
    if st.button("＋  Start a new chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pop("pending_question", None)
        st.rerun()
    st.markdown(
        '<div class="note">For learning and demonstration. Check the cited handbook pages for the full policy wording.</div>',
        unsafe_allow_html=True,
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown('<div class="eyebrow">Your HR handbook companion</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Good questions deserve<br>clear answers.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Ask about workplace policies, benefits, or procedures. I’ll look through the handbook and include source pages when I can.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-label">Try asking</div>', unsafe_allow_html=True)
    prompt_columns = st.columns(3)
    for column, suggestion in zip(prompt_columns, SUGGESTIONS):
        with column:
            if st.button(suggestion, key=f"suggestion_{SUGGESTIONS.index(suggestion)}", use_container_width=True):
                st.session_state.pending_question = suggestion
                st.rerun()
else:
    st.markdown('<div class="eyebrow">HR Policy Assistant</div>', unsafe_allow_html=True)
    st.markdown("## Ask the handbook")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"📚  Sources ({len(message['sources'])})"):
                for source in message["sources"]:
                    section = source.get("section_path") or "HR handbook"
                    page = source.get("page") or "page not provided"
                    st.markdown(f"**{section}**  ·  p. {page}")

question = st.chat_input("Ask a question about the HR handbook…")
if not question:
    question = st.session_state.pop("pending_question", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook…"):
            try:
                response = httpx.post(API_URL, json={"question": question}, timeout=60)
                response.raise_for_status()
                result = response.json()
                answer = result.get("answer", "I could not find an answer in the handbook.")
                sources = result.get("sources", [])
                st.markdown(answer)
                if sources:
                    with st.expander(f"📚  Sources ({len(sources)})"):
                        for source in sources:
                            section = source.get("section_path") or "HR handbook"
                            page = source.get("page") or "page not provided"
                            st.markdown(f"**{section}**  ·  p. {page}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except httpx.HTTPError:
                error = "I couldn’t reach the HR answer service. Please try again in a moment."
                st.error(error)
                st.session_state.messages.append({"role": "assistant", "content": error})
