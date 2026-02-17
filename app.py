#Since I am getting error in SSL verification, I am setting this so that I can continue 
#my development. The below line will be added in main.py and app.py
#import ssl
#ssl._create_default_https_context = ssl._create_unverified_context
# ---- FORCE TIKTOKEN OFFLINE (PRODUCTION-SAFE) ----
import os
from pathlib import Path
import tiktoken.load
import certifi

BASE_DIR = Path(__file__).resolve().parent
TIKTOKEN_DIR = BASE_DIR / "vendor" / "tiktoken"


CA_PATH = r"C:\Misc\certs\corp-root.pem"
os.environ["SSL_CERT_FILE"] = CA_PATH
os.environ["REQUESTS_CA_BUNDLE"] = CA_PATH
os.environ["HTTPX_CA_BUNDLE"] = CA_PATH
os.environ["OPENAI_CA_BUNDLE"] = CA_PATH

os.environ["TIKTOKEN_CACHE_DIR"] = str(TIKTOKEN_DIR)
os.environ["TIKTOKEN_CACHE"] = str(TIKTOKEN_DIR)

def _offline_read_file(path: str):
    filename = Path(path).name
    local_file = TIKTOKEN_DIR / filename

    if not local_file.exists():
        raise RuntimeError(
            f"Missing tiktoken file: {filename} "
            f"(expected in {TIKTOKEN_DIR})"
        )
    data = local_file.read_bytes()

    if len(data) < 1_000_000:  # sanity check (~1.6MB expected)
        raise RuntimeError(
            f"Invalid tiktoken file {filename} (file too small). "
            f"Likely downloaded incorrectly."
        )

    return data

# FORCE offline mode
tiktoken.load.read_file = _offline_read_file

##************************************************************

import streamlit as st
from main import build_chatbot, get_history

st.set_page_config(page_title="📚 Document Chatbot with Memory", layout="centered")

st.title("📚 Document Q&A Chatbot (with Memory)")
st.caption("Powered by LangChain + LangGraph + Chroma")

if "session_id" not in st.session_state:
    st.session_state.session_id = "streamlit-session"

if "chatbot" not in st.session_state:
    with st.spinner("Loading and indexing documents..."):
        st.session_state.chatbot = build_chatbot("C:/Documentation")
        st.session_state.chat_history = []

graph = st.session_state.chatbot
history = get_history(st.session_state.session_id)

user_q = st.chat_input("Ask something about your documents...")

if user_q:
    history.add_user_message(user_q)

    outputs = graph.invoke({
        "question": user_q,
        "messages": history.messages
    })

    answer = outputs["answer"]
    history.add_ai_message(answer)

    st.session_state.chat_history.append(("You", user_q))
    st.session_state.chat_history.append(("Assistant", answer))

for speaker, text in st.session_state.chat_history:
    if speaker == "You":
        st.markdown(f"**🧑‍💬 You:** {text}")
    else:
        st.markdown(f"**🤖 Assistant:** {text}")
        #st.markdown(f"Chat History: {st.session_state.chat_history}")
