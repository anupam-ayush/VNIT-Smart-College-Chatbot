# 🎓 VNIT Smart College Chatbot

An agentic, programme-aware RAG chatbot built with **LangGraph**, **LangChain**, **FAISS**, **Groq**, and **Streamlit** to help **VNIT Nagpur** students query official academic rules, fee structures, and general college questions through a single conversational interface.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Conditional%20Routing-orange)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Store-blueviolet)

---

## ✨ Key Features

* **Programme-Aware Personalization:** Supports **B. Tech.**, **B. Arch.**, **M. Tech.**, and **M. Sc.** students, tailoring retrieval queries and responses to the selected programme.
* **3-Way Conditional Routing (LangGraph):** Automatically classifies each query and routes it to the appropriate path:
  1. **Academic Rules RAG** — attendance, exams, grading, credits, promotion, summer training, and degree requirements.
  2. **Fee Structure RAG** — tuition, semester estimates, JoSAA / CCMT / CCMN / DASA / ICCR / SII admissions, refunds, and charges across 10 official fee documents.
  3. **General LLM** — greetings and general queries answered directly without unnecessary vector search.
* **Context-Aware Multi-Turn Memory:** Uses LangGraph's `InMemorySaver` checkpointer with per-session `thread_id` tracking to maintain conversational history and LLM-based **query rewriting** to resolve follow-up questions accurately. Memory is maintained during the application session and is not persistent across restarts.
* **Grounded Answers with Citations:** Injects source PDF filenames and 1-indexed page numbers into retrieved context and instructs the LLM to decline rather than fabricate college policies or fee amounts.
* **Interactive Streamlit Interface:**
  * Sidebar programme selector with automatic chat & memory reset on programme switch
  * Route indicator badges (`📘 Academic Rules RAG`, `💰 Fee Structure RAG`, `💬 General LLM`)
  * Expandable **retrieved document context** viewer for transparency
  * Built-in **LangGraph workflow diagram** viewer

---

## 🔀 Workflow Architecture

```mermaid
flowchart TD
    A([START]) --> B[classifier]
    B -->|academic| C[academic_rag]
    B -->|fee| D[fee_rag]
    B -->|general| E[general]
    C --> F[response]
    D --> F[response]
    E --> F[response]
    F --> G([END])
```

| Node | Responsibility |
| :--- | :--- |
| **`classifier`** | Classifies the user's latest query (using recent chat history for follow-ups) into `academic`, `fee`, or `general`. |
| **`academic_rag`** | Rewrites follow-up queries with the student's programme and retrieves top-6 chunks from the Academic Rules PDF. |
| **`fee_rag`** | Rewrites follow-up queries with the student's programme and retrieves top-10 chunks across all 10 fee structure PDFs. |
| **`general`** | Skips retrieval (`NO_RETRIEVAL_NEEDED`) for casual or non-document queries. |
| **`response`** | Generates a grounded, programme-tailored response using retrieved chunks (if any) and conversation memory. |

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Orchestration & Memory** | LangGraph (`StateGraph`, `InMemorySaver`, `add_messages`) |
| **LLM Inference** | Groq (`openai/gpt-oss-20b` via `langchain-groq`) |
| **Embeddings** | HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`) |
| **Vector Store** | FAISS (`faiss-cpu`) |
| **PDF Ingestion** | `PyPDFLoader` + `RecursiveCharacterTextSplitter` |
| **Frontend** | Streamlit (`@st.cache_resource`, session-scoped `thread_id`) |

---

## 📚 Knowledge Base (11 Official PDFs)

* **Academics (1 PDF):**
  * `Academic-Rules-and-Regulations-Updated-in-June-2023.pdf`
* **Fees & Admissions (10 PDFs):**
  * `4 Year Fee Estimate for Bachelor of Technology.pdf`
  * `5 Year Fee Estimate for Bachelor of Architecture.pdf`
  * `2 Year Fee Estimate for Master of Technology.pdf`
  * `2 Year Fee Estimate for Master of Science.pdf`
  * `M. Tech EVT Fee Estimate (1).pdf`
  * `Fees Information B Tech B Arch Admission thr JoSAA 2023.pdf`
  * `Fees Information M Tech Admission thr CCMT 2023.pdf`
  * `Fees Information M Sc Admission thr CCMN 2023.pdf`
  * `Fees-for-NRI_Foreign-Nationals-for-DASA_ICCR_MEA-Admission.pdf`
  * `Fee for NRI_Foreign National for DAS_ICCR_SiI admissions -2025 onwards.pdf`

---

## 📸 Demo

<!-- VNIT Smart College Chatbot in action.

![VNIT Smart College Chatbot Demo](assets/clip.gif) -->
<p align="center">
  <img src="assets/clip.gif" width="900" alt="VNIT Smart College Chatbot Demo">
</p>

---

## 📂 Project Structure

```text
VNIT-Smart-College-Chatbot/
├── vnit_chatbot_app.py              # Streamlit web application
├── vnit_chatbot_conditional_rag.py  # CLI version of the chatbot
├── requirements.txt                 # Python dependencies
├── .env                             # Environment variable 
├── .gitignore                       # Ignored files and directories
├── README.md                        # Project documentation
└── *.pdf                            # Official VNIT academic & fee PDFs (11 files)
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/anupam-ayush/VNIT-Smart-College-Chatbot.git
cd VNIT-Smart-College-Chatbot
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
Create `.env` and add your Groq API key:
```env
GROQ_API_KEY=your_actual_groq_api_key
```

### 5. Run the application

**Streamlit Web App:**
```bash
streamlit run vnit_chatbot_app.py
```

**CLI Version:**
```bash
python vnit_chatbot_conditional_rag.py
```
---

## ⚠️ Limitations

* Responses depend on the quality and coverage of the
  indexed PDF documents.
* Retrieval may occasionally miss relevant information.
* Conversation memory is session-based and is not permanently stored.
* **Programme-Specific Retrieval:** Currently, the fee retriever searches across all 10 fee-related PDFs together. Consequently, a B.Tech student could potentially retrieve fee information from M.Tech or M.Sc documents. Programme-specific metadata filtering is not yet fully implemented.

---

## 🚀 Future Improvements

* **Metadata-Based Retrieval:** Attach metadata such as programme, admission year, document type, admission category and effective date to PDF chunks. Ensure students receive information relevant to their selected programme.
* **Reranking Retrieved Documents:** Introduce a cross-encoder reranker to reorder retrieved chunks based on their relevance to the student's actual question, improving the quality of the context supplied to the LLM.
* **Version-Aware Document Retrieval:** Improve document version handling by identifying admission years, effective dates and historical fee structures, allowing the chatbot to distinguish current information from older records.

---

## ⚠️ Disclaimer

This chatbot is an independent student project built for informational convenience using publicly available VNIT Nagpur academic and fee PDFs (2023–2025). Always verify critical academic regulations, deadlines, and fee figures with the official VNIT Nagpur website or the Academic/Accounts section.