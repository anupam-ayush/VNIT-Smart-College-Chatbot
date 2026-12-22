import uuid
from pathlib import Path
from typing import TypedDict, Annotated, Literal

import streamlit as st
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

BASE_DIR = Path(__file__).parent

# --- Page Config ---
st.set_page_config(
    page_title="VNIT Smart College Chatbot",
    page_icon="🎓",
    layout="centered",
)

# --- 1) State ---
class State(TypedDict):
    programme: str
    message: Annotated[list, add_messages]
    query_type: str  # [academic, fee, general]
    retrieved_context: str


# --- 2) Cached RAG & Graph Setup (runs once per server start) ---
@st.cache_resource(show_spinner="Loading college documents and building chatbot...")
def init_chatbot():
    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

    def build_retriever(pdf_paths: list[Path], k: int = 6):
        all_documents = []

        for pdf_path in pdf_paths:
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF not found: {pdf_path}")

            loader = PyPDFLoader(str(pdf_path))
            all_documents.extend(loader.load())

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
        )

        chunks = splitter.split_documents(all_documents)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        return vectorstore.as_retriever(search_kwargs={"k": k})

    academic_pdfs = [
        BASE_DIR / "Academic-Rules-and-Regulations-Updated-in-June-2023.pdf",
    ]

    fee_pdfs = [
        BASE_DIR / "2 Year Fee Estimate for Master of Science.pdf",
        BASE_DIR / "Fees Information B Tech B Arch Admission thr JoSAA 2023.pdf",
        BASE_DIR / "2 Year Fee Estimate for Master of Technology.pdf",
        BASE_DIR / "Fees Information M Sc Admission thr CCMN 2023.pdf",
        BASE_DIR / "4 Year Fee Estimate for Bachelor of Technology.pdf",
        BASE_DIR / "Fees Information M Tech Admission thr CCMT 2023.pdf",
        BASE_DIR / "5 Year Fee Estimate for Bachelor of Architecture.pdf",
        BASE_DIR / "Fees-for-NRI_Foreign-Nationals-for-DASA_ICCR_MEA-Admission.pdf",
        BASE_DIR / "Fee for NRI_Foreign National for DAS_ICCR_SiI admissions -2025 onwards.pdf",
        BASE_DIR / "M. Tech EVT Fee Estimate (1).pdf",
    ]

    academic_retriever = build_retriever(academic_pdfs, k=6)
    fee_retriever = build_retriever(fee_pdfs, k=10)
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.4)

    # --- Helpers ---
    def format_history(messages, limit: int = 4) -> str:
        return "\n".join(f"{m.type}: {m.content}" for m in messages[-limit:])

    def format_retrieved_context(docs) -> str:
        context = ""
        for doc in docs:
            source = Path(doc.metadata.get("source", "Unknown document")).name
            page = doc.metadata.get("page")
            page_display = page + 1 if isinstance(page, int) else "Unknown"

            context += (
                f"\n\nSource: {source}\n"
                f"Page: {page_display}\n"
                f"Content:\n{doc.page_content}\n"
                f"{'-' * 50}"
            )
        return context.strip()

    def rewrite_query(state: State) -> str:
        messages = state["message"]
        current_query = messages[-1].content
        programme = state.get("programme", "")

        if len(messages) <= 1:
            return f"{programme} {current_query}".strip()

        history_text = format_history(messages[:-1], limit=4)
        prompt = (
            f"Rewrite the student's latest question into a short, standalone search query "
            f"for a {programme} student. Resolve pronouns using the chat history. "
            f"Return ONLY the rewritten query.\n\n"
            f"History:\n{history_text}\n\n"
            f"Latest question: {current_query}"
        )
        return llm.invoke(prompt).content.strip()

    # --- Nodes ---
    def classifier_node(state: State) -> dict:
        last_message = state["message"][-1].content
        history_text = format_history(state["message"][:-1])

        prompt = (
            "Classify the following student query into exactly one category: "
            "'academic', 'fee', or 'general'.\n"
            "Use previous conversation to understand follow-up questions.\n\n"
            "Use 'academic' for questions about attendance, exams, grading, credits, "
            "promotion, course structure, summer training, or degree requirements.\n"
            "Use 'fee' for questions about tuition, payment, refund, late charges, "
            "scholarships, or any money-related topic.\n"
            "Use 'general' for greetings, casual talk, or anything not related to "
            "the college rules or fee.\n\n"
            f"Previous conversation:\n{history_text}\n\n"
            f"Query: {last_message}\n\n"
            "Return only one word: academic, fee, or general."
        )

        response = llm.invoke(prompt)
        category = response.content.strip().lower()

        if "academic" in category:
            category = "academic"
        elif "fee" in category:
            category = "fee"
        else:
            category = "general"

        return {"query_type": category}

    def academic_rag_node(state: State) -> dict:
        query = rewrite_query(state)
        docs = academic_retriever.invoke(query)
        return {"retrieved_context": format_retrieved_context(docs)}

    def fee_rag_node(state: State) -> dict:
        query = rewrite_query(state)
        docs = fee_retriever.invoke(query)
        return {"retrieved_context": format_retrieved_context(docs)}

    def general_node(state: State) -> dict:
        return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}

    def response_node(state: State) -> dict:
        query = state["message"][-1].content
        programme = state.get("programme", "Unknown")
        context = state["retrieved_context"]
        history_text = format_history(state["message"][:-1])

        if context == "NO_RETRIEVAL_NEEDED":
            prompt = (
                f"You are a friendly college assistant talking to a {programme} student.\n"
                f"Previous conversations:\n{history_text}\n\n"
                f"Answer this question using your own general knowledge and previous conversations:\n\n{query}"
            )
        else:
            prompt = (
                f"You are a college assistant helping a {programme} student. "
                f"Use the following context from the official college documents and previous conversations to answer "
                f"the question accurately. If the answer is not available in the context, "
                f"clearly say that the official documents do not provide enough information. "
                f"Do not invent college policies or fee amounts. "
                f"If the context mentions specific figures for "
                f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
                f"Context:\n{context}\n\n"
                f"Previous conversations:\n{history_text}\n\n"
                f"Current Question:\n{query}\n\n"
                f"Give a clear, friendly, and precise answer."
            )

        response = llm.invoke(prompt)
        return {"message": [("ai", response.content.strip())]}

    # --- Router ---
    def route_query(state: State) -> Literal["academic_rag", "fee_rag", "general"]:
        if state["query_type"] == "academic":
            return "academic_rag"
        elif state["query_type"] == "fee":
            return "fee_rag"
        else:
            return "general"

    # --- Build Graph ---
    graph = StateGraph(State)
    graph.add_node("classifier", classifier_node)
    graph.add_node("academic_rag", academic_rag_node)
    graph.add_node("fee_rag", fee_rag_node)
    graph.add_node("general", general_node)
    graph.add_node("response", response_node)

    graph.add_edge(START, "classifier")
    graph.add_conditional_edges("classifier", route_query)
    graph.add_edge("academic_rag", "response")
    graph.add_edge("fee_rag", "response")
    graph.add_edge("general", "response")
    graph.add_edge("response", END)

    memory = InMemorySaver()
    return graph.compile(checkpointer=memory)


@st.cache_data(show_spinner=False)
def get_workflow_diagram(_app):
    try:
        return _app.get_graph().draw_mermaid_png()
    except Exception:
        return None


app = init_chatbot()

# --- 3) Session State ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

ROUTE_BADGES = {
    "academic": "📘 Academic Rules RAG",
    "fee": "💰 Fee Structure RAG",
    "general": "💬 General LLM",
}

def reset_chat():
    st.session_state.chat_history = []
    st.session_state.thread_id = str(uuid.uuid4())

# --- 4) Sidebar ---
with st.sidebar:
    st.title("🎓 Student Programme")
    student_programme = st.radio(
        "Select your programme:",
        options=["B. Tech.", "B. Arch.", "M. Tech.", "M. Sc."],
        index=0,
        on_change=reset_chat,
    )
    st.info(f"Active programme: **{student_programme}**")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.thread_id = str(uuid.uuid4())  # Reset LangGraph memory too
        st.rerun()

    # st.divider()
    # with st.expander("🔀 View LangGraph Workflow"):
    #     diagram = get_workflow_diagram(app)
    #     if diagram:
    #         st.image(diagram, use_container_width=True)
    #     else:
    #         st.caption("Could not render diagram (requires internet access for Mermaid).")

# --- 5) Main Chat UI ---
st.title("VNIT Smart College Chatbot")
st.caption(
    f"Ask anything about academics, fees, or general topics — tailored for **{student_programme}**."
)

# Render existing messages
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            route = msg.get("route")
            if route in ROUTE_BADGES:
                st.caption(f"Route taken: {ROUTE_BADGES[route]}")
            if msg.get("context") and msg["context"] != "NO_RETRIEVAL_NEEDED":
                with st.expander("View retrieved document context"):
                    st.text(msg["context"])

# Handle new input
if user_query := st.chat_input("Ask about attendance, exams, fees, or anything else..."):
    if user_query.strip():
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = app.invoke(
                    {
                        "programme": student_programme,
                        "message": [("human", user_query)],
                    },
                    config=config,
                )

                answer = result["message"][-1].content
                route = result.get("query_type", "general")
                context = result.get("retrieved_context", "NO_RETRIEVAL_NEEDED")

            st.markdown(answer)
            if route in ROUTE_BADGES:
                st.caption(f"Route taken: {ROUTE_BADGES[route]}")
            if context != "NO_RETRIEVAL_NEEDED":
                with st.expander("View retrieved document context"):
                    st.text(context)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "route": route,
            "context": context,
        })