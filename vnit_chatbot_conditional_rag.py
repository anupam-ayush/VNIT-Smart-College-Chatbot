

import os
from typing import TypedDict, Annotated, Literal
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

BASE_DIR = Path(__file__).parent

#1) building the rag retrievers

embeddings = HuggingFaceEmbeddings(model = "sentence-transformers/all-MiniLM-L6-v2")

def build_retriever(pdf_paths: list, k: int = 6):
    
    
    all_documents =[]

    for pdf_path in pdf_paths:

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
    
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()

        all_documents.extend(documents)
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 800,
        chunk_overlap = 100
    )

    chunks = splitter.split_documents(all_documents)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore.as_retriever(search_kwargs = {"k":k})


# Academic PDF
academic_pdfs = [
    BASE_DIR / "Academic-Rules-and-Regulations-Updated-in-June-2023.pdf"
]

# 10 fee PDFs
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


#2) create state

class State(TypedDict):
    programme: str
    # chat history using reducer
    message: Annotated[list, add_messages]
    query_type: str #[acadeamic, fee, general chat]
    retrieved_context: str


#3) create nodes

def format_history(messages, limit=4) -> str:
    return "\n".join(f"{m.type}: {m.content}" for m in messages[-limit:])


def classifier_node(state: State) -> dict:
    """
    Look at the latest user message and decide which path to take.
    """
    # messages = state["message"]

    # history = messages[-5:-1]


    last_message = state['message'][-1].content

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
        f"Previous conversation: {format_history(state["message"][:-1])}\n\n"
        f"Query: {last_message}\n\n"
        "Return only one word: academic, fee, or general."
    )

    response = llm.invoke(prompt)
    category  = response.content.strip().lower()

    if "academic" in category:
        category = "academic"
    elif "fee" in category:
        category = "fee"
    else:
        category = "general"

    return {"query_type": category}

#formatting the context using meta data for no confusion
def format_retrieved_context(docs):

    context = ""

    for doc in docs:

        source = Path(
            doc.metadata.get("source", "Unknown document")
        ).name

        page = doc.metadata.get("page")
        page_display = page + 1 if isinstance(page, int) else "Unknown"

        context += (
            f"\n\nSource: {source}\n"
            f"Page: {page_display}\n"
            f"Content:\n{doc.page_content}\n"
            f"{'-' * 50}"
        )

    return context


# def get_contextual_query(state: State):

#     messages = state["message"]

#     history = messages[-5:-1]

#     previous_conversation = "\n".join(
#         f"{msg.type}: {msg.content}"
#         for msg in history
#     )

#     current_query = messages[-1].content

#     return f""" Previous conversation: {previous_conversation}\n Current question: {current_query}"""

def rewrite_query(state: State) -> str:
    messages = state["message"]
    current_query = messages[-1].content
    programme = state.get("programme", "")

    if len(messages) <= 1:
        return f"{programme} {current_query}".strip()

    history_text = "\n".join(f"{m.type}: {m.content}" for m in messages[-5:-1])
    prompt = (
        f"Rewrite the student's latest question into a short, standalone search query "
        f"for a {programme} student. Resolve pronouns using the chat history. "
        f"Return ONLY the rewritten query.\n\n"
        f"History:\n{history_text}\n\n"
        f"Latest question: {current_query}"
    )
    return llm.invoke(prompt).content.strip()


def academic_rag_node(state: State) -> dict:
    """
    Retrieves relevant chunks from the academics handbook.
    """
    query = rewrite_query(state)
    # query = get_contextual_query(state)
    # query = state["message"][-1].content
    docs = academic_retriever.invoke(query)
    context = format_retrieved_context(docs)
    # context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}

def fee_rag_node(state: State) -> dict:
    """
    Retrieves relevant chunks from the fee structure PDF.
    """
    query = rewrite_query(state)
    # query = get_contextual_query(state)
    # query = state["message"][-1].content
    docs =  fee_retriever.invoke(query)
    context = format_retrieved_context(docs)
    # context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}

def general_node(state: State) -> dict:
    """
    Answer directly using LLM's own knowledge, no retrieval needed.
    """

    return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}




def response_node(state: State) -> dict:
    """
    Generates the final answer, personalised using the student's programme.
    """
    
    query = state["message"][-1].content
    programme = state.get("programme", "Unknown")
    context = state["retrieved_context"]
    
    #chat history
    # history = state["message"][:-1]

    if context == "NO_RETRIEVAL_NEEDED":
        prompt = (
            f"You are a friendly college assistant talking to a {programme} student. "
            f"Previous conversations:\n{format_history(state["message"][:-1])}\n\n"
            f"Answer this question using your own general knowledge and previous conversations:\n\n{query}"
        )
    else:
        prompt = (
            f"You are a college assistant helping a {programme} student. "
            f"Use the following context from the official college documents and previous conversations to answer "
            f"the question accurately. If the answer is not available in the context,"
            f"clearly say that the official documents do not provide enough information."
            f"Do not invent college policies or fee amounts."
            f"If the context mentions specific figures for "
            f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
            f"Context:\n{context}\n\n"
            f"Previous conversations:\n{format_history(state["message"][:-1])}\n\n"
            f"Current Question:\n{query}\n\n"
            f"Give a clear, friendly, and precise answer."
        )
    
    response = llm.invoke(prompt)
    return {"message": [("ai", response.content.strip())]}

#4) router function
#return the edge name
def route_query(state: State) -> Literal['academic_rag', "fee_rag", "general"]:

    if state['query_type'] == 'academic':
        return "academic_rag"
    elif state['query_type'] == 'fee':
        return "fee_rag"
    else:
        return "general"

#5) building the graph

graph = StateGraph(State)

graph.add_node("classifier", classifier_node)
graph.add_node("academic_rag", academic_rag_node)
graph.add_node("fee_rag", fee_rag_node)
graph.add_node("general", general_node)
graph.add_node("response", response_node)

#edges
graph.add_edge(START, "classifier")
graph.add_conditional_edges("classifier", route_query)

graph.add_edge("academic_rag", "response")
graph.add_edge("fee_rag", "response")
graph.add_edge("general", "response")

graph.add_edge("response", END)


# app = graph.compile()
memory = InMemorySaver()
app = graph.compile(checkpointer=memory)

#6) runn

print("\nWelcome to the college chatbot.")

print("Which programme are you in?")
print("1. B. Tech.")
print("2. B. Arch.")
print("3. M. Tech.")
print("4. M. Sc.")

choice = input("\nEnter 1, 2, 3 or 4: ").strip()

programme_map = {
    "1": "B. Tech.",
    "2": "B. Arch.",
    "3": "M. Tech.",
    "4": "M. Sc."
}

student_programme = programme_map.get(choice, "B. Tech.")   #default to B. tech.

print(f"\nGreat! You're set as a {student_programme} student.")

# Create a unique ID for this conversation
thread_id = f"student_{student_programme}_101"

# Configuration passed to LangGraph
config = {
    "configurable": {
        "thread_id": thread_id
    }
}


while True:

    user_query = input("You: ")
    if not user_query.strip(): 
        continue

    if user_query.lower() in ["exit", "quit", "q", "0"]:
        break

    result = app.invoke(
        {
            "programme": student_programme,
            "message": [("human", user_query)]
        },
        config=config
    )

    print(f"Assistant: {result['message'][-1].content}")


# png_bytes = app.get_graph().draw_mermaid_png()

# with open("conditional_workflow.png", "wb") as f:
#     f.write(png_bytes)

# print("Workflow diagram saved!")