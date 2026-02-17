#Since I am getting error in SSL verification, I am setting this so that I can continue 
#my development. The below line will be added in main.py and app.py
#import ssl
#ssl._create_default_https_context = ssl._create_unverified_context
# ---- FORCE TIKTOKEN OFFLINE (PRODUCTION-SAFE) ----
import os
from pathlib import Path
import tiktoken.load
import certifi
import ssl

CA_PATH = r"C:\Misc\certs\corp-root.pem"
os.environ["SSL_CERT_FILE"] = CA_PATH
os.environ["REQUESTS_CA_BUNDLE"] = CA_PATH
os.environ["HTTPX_CA_BUNDLE"] = CA_PATH
os.environ["OPENAI_CA_BUNDLE"] = CA_PATH

BASE_DIR = Path(__file__).resolve().parent
TIKTOKEN_DIR = BASE_DIR / "vendor" / "tiktoken"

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
# -------------------------------------------------

##************************************************************
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph
from docloader import load_and_split_docs
from src.vector.buildvector import build_vector_store
from typing import TypedDict, List

from langchain_core.messages import BaseMessage
from langchain_community.chat_message_histories import ChatMessageHistory



class GraphState(TypedDict):
    question: str
    docs: list
    draft: str
    answer: str
    messages: List[BaseMessage]


load_dotenv()  

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found. Please set it in .env")
#os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")  

# simple in-memory store (can later swap to Redis / SQLite)
_CHAT_STORE = {}

def get_history(session_id: str) -> ChatMessageHistory:
    if session_id not in _CHAT_STORE:
        _CHAT_STORE[session_id] = ChatMessageHistory()
    return _CHAT_STORE[session_id]

# ----------------------------
# Build LangGraph workflow
# ----------------------------
def build_langgraph_workflow(retriever):
    graph = StateGraph(GraphState)

    def retrieve_docs(state: GraphState):
        docs = retriever.invoke(state["question"])
        return {"docs": docs}

    def generate_answer(state: GraphState):
        context = "\n\n".join(
            f"[{d.metadata.get('source','?')} - page {d.metadata.get('page','?')}]\n{d.page_content}"
            for d in state["docs"]
        )

        prompt = ChatPromptTemplate.from_template(
            "You are a helpful assistant.\n\n"
            "Conversation so far:\n{messages}\n\n"
            "Question: {question}\n\n"
            "Context:\n{context}"
        )

        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        response = llm.invoke(
            prompt.format_messages(
                question=state["question"],
                context=context,
                messages=state["messages"]
            )
        )

        return {"draft": response.content}

    def refine_answer(state: GraphState):
        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        prompt = ChatPromptTemplate.from_template(
            "Improve the draft answer for clarity and continuity.\n\n"
            "Conversation so far:\n{messages}\n\n"
            "Draft:\n{draft}"
        )

        response = llm.invoke(
            prompt.format_messages(
                messages=state["messages"],
                draft=state["draft"]
            )
        )

        return {"answer": response.content}

    graph.add_node("retrieve_docs", retrieve_docs)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("refine_answer", refine_answer)

    graph.set_entry_point("retrieve_docs")
    graph.add_edge("retrieve_docs", "generate_answer")
    graph.add_edge("generate_answer", "refine_answer")

    return graph.compile()

# ----------------------------
# Build chatbot
# ----------------------------

def build_chatbot(root_folder="C:/Documentation"):
    print("Loading and splitting documents from:", root_folder)
    docs = load_and_split_docs(root_folder)
    retriever = build_vector_store(docs)
    return build_langgraph_workflow(retriever)

