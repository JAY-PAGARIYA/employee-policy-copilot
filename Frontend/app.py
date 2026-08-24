from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI


# =========================================================
# CONFIGURATION
# =========================================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

CORPUS_DIR = BASE_DIR / "CORPUS"
CHROMA_DIR = BASE_DIR / "chroma_db"


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Employee Policy Copilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# ONLY TEXT COLOR FIX
# =========================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #f7f9fc;
}

/* Main text */
.main .block-container {
    color: #111827 !important;
}

.main .block-container p,
.main .block-container span,
.main .block-container li {
    color: #111827 !important;
}


/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

section[data-testid="stSidebar"] * {
    color: #f9fafb;
}


/* Title */
.title {
    font-size: 38px;
    font-weight: 700;
    margin-bottom: 4px;
    color: #111827 !important;
}

.subtitle {
    color: #4b5563 !important;
    font-size: 16px;
    margin-bottom: 25px;
}


/* Policy cards */
.policy-card {
    background-color: #1f2937;
    border: 1px solid #374151;
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 8px;
    color: #f9fafb !important;
}

.policy-card b {
    color: #93c5fd !important;
}


/* Info cards */
.info-card {
    background-color: white;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 20px;
    min-height: 120px;
    color: #111827 !important;
}

.info-card h3 {
    color: #111827 !important;
}

.info-card p {
    color: #4b5563 !important;
}


/* Chat messages */
[data-testid="stChatMessage"] p {
    color: #111827 !important;
}

[data-testid="stChatMessage"] li {
    color: #111827 !important;
}


/* Expander */
[data-testid="stExpander"] p {
    color: #111827 !important;
}

[data-testid="stExpander"] h3 {
    color: #111827 !important;
}


/* Chat input */
[data-testid="stChatInput"] textarea {
    color: #111827 !important;
}


/* Hide default menu */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD EMBEDDINGS
# =========================================================

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# =========================================================
# LOAD VECTOR DATABASE
# =========================================================

@st.cache_resource
def load_vectorstore():

    embeddings = load_embeddings()

    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings
    )


# =========================================================
# LOAD GEMINI
# =========================================================

@st.cache_resource
def load_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0,
        max_retries=5
    )


# =========================================================
# GET POLICY NAMES
# =========================================================

def get_policy_names():

    if not CORPUS_DIR.exists():
        return []

    files = sorted(
        CORPUS_DIR.glob("*.pdf")
    )

    policy_names = []

    for file in files:

        name = file.stem

        name = name.replace(
            "TechV-Flash_",
            ""
        )

        name = name.replace(
            "_",
            " "
        )

        policy_names.append(name)

    return policy_names


# =========================================================
# CLEAN SOURCE NAME
# =========================================================

def clean_source(source):

    if not source:
        return "Unknown Policy"

    name = Path(source).stem

    name = name.replace(
        "TechV-Flash_",
        ""
    )

    name = name.replace(
        "_",
        " "
    )

    return name


# =========================================================
# GET GEMINI TEXT
# =========================================================

def get_response_text(response):

    if hasattr(response, "text"):

        try:

            if response.text:
                return response.text

        except Exception:
            pass

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        texts = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":

                    texts.append(
                        item.get("text", "")
                    )

        if texts:
            return "\n".join(texts)

    return str(content)


# =========================================================
# ASK POLICY COPILOT
# =========================================================

def ask_policy_copilot(query):

    vectorstore = load_vectorstore()

    llm = load_llm()


    # Retrieve relevant chunks

    docs = vectorstore.similarity_search(
        query,
        k=3
    )


    # Create context

    context_parts = []

    for doc in docs:

        source = clean_source(
            doc.metadata.get("source")
        )

        page = doc.metadata.get(
            "page_label"
        )

        if page is None:

            page = (
                doc.metadata.get(
                    "page",
                    0
                )
                + 1
            )


        context_parts.append(
            f"""
Policy Source: {source}

Page: {page}

Content:
{doc.page_content}
"""
        )


    context = "\n\n".join(
        context_parts
    )


    # Prompt

    prompt = f"""
You are an Employee Policy Copilot for TechV-Flash.

Answer the employee's question using ONLY the provided
company policy context.

Rules:

1. Do not invent policy information.
2. Do not make assumptions.
3. If the answer is not present in the context, say:
"I could not find this information in the provided company policies."
4. Keep the answer clear and concise.
5. Preserve exact numbers, dates and conditions.
6. Do not use outside knowledge.

Company Policy Context:

{context}

Employee Question:

{query}

Answer:
"""


    # Generate answer

    response = llm.invoke(
        prompt
    )


    answer = get_response_text(
        response
    )


    return answer, docs


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="
            font-size:28px;
            font-weight:700;
            color:#ffffff;
        ">
            🤖 Policy Copilot
        </div>

        <div style="
            color:#9ca3af;
            margin-top:5px;
        ">
            Employee Policy Assistant
        </div>
        """,
        unsafe_allow_html=True
    )


    st.divider()


    # Company Policies

    st.markdown(
        "### 📚 Company Policies"
    )


    policies = get_policy_names()


    if policies:

        for number, policy in enumerate(
            policies,
            start=1
        ):

            st.markdown(
                f"""
                <div class="policy-card">
                    <b>{number:02d}</b>
                    &nbsp;&nbsp;
                    {policy}
                </div>
                """,
                unsafe_allow_html=True
            )

    else:

        st.info(
            "No policy PDFs found in CORPUS."
        )


    st.divider()


    # Previous Questions

    st.markdown(
        "### 🕘 Previous Questions"
    )


    previous_questions = [
        message["content"]
        for message in st.session_state.messages
        if message["role"] == "user"
    ]


    if previous_questions:

        for question in reversed(
            previous_questions[-8:]
        ):

            short_question = question

            if len(short_question) > 55:

                short_question = (
                    short_question[:55]
                    + "..."
                )

            st.caption(
                "• " + short_question
            )

    else:

        st.caption(
            "Your questions will appear here."
        )


    st.divider()


    # Clear conversation

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown(
    '<div class="title">🤖 Employee Policy Copilot</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Ask questions about company policies and get
        context-grounded answers from official policy documents.
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# WELCOME SECTION
# =========================================================

if not st.session_state.messages:

    col1, col2, col3 = st.columns(3)


    with col1:

        st.markdown(
            """
            <div class="info-card">

                <h3>📚 Policy Knowledge</h3>

                <p>
                    Search across all company policy documents.
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )


    with col2:

        st.markdown(
            """
            <div class="info-card">

                <h3>🎯 RAG Powered</h3>

                <p>
                    Answers are generated using retrieved
                    policy context.
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )


    with col3:

        st.markdown(
            """
            <div class="info-card">

                <h3>🔎 Transparent</h3>

                <p>
                    View the retrieved chunks behind each answer.
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )


    st.markdown(
        "### 💡 Try asking"
    )


    example_questions = [

        "How many days of PTO do full-time employees get?",

        "How many sick leaves are available?",

        "What is the notice period for L1-L3 employees?",

        "What is the travel policy?"

    ]


    cols = st.columns(2)


    for index, question in enumerate(
        example_questions
    ):

        with cols[index % 2]:

            st.info(
                "💬 " + question
            )


# =========================================================
# DISPLAY PREVIOUS CHAT
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


        if message["role"] == "assistant":

            docs = message.get(
                "docs",
                []
            )


            if docs:

                with st.expander(
                    f"🔎 View Retrieved Policy Chunks ({len(docs)})"
                ):

                    for index, doc in enumerate(
                        docs,
                        start=1
                    ):

                        source = clean_source(
                            doc.metadata.get(
                                "source"
                            )
                        )


                        page = doc.metadata.get(
                            "page_label"
                        )


                        if page is None:

                            page = (
                                doc.metadata.get(
                                    "page",
                                    0
                                )
                                + 1
                            )


                        st.markdown(
                            f"### Chunk {index}"
                        )


                        st.caption(
                            f"📄 {source}  •  Page {page}"
                        )


                        st.write(
                            doc.page_content
                        )


                        if index < len(docs):

                            st.divider()


# =========================================================
# CHAT INPUT
# =========================================================

query = st.chat_input(
    "Ask your employee policy question..."
)


# =========================================================
# PROCESS QUERY
# =========================================================

if query:

    # User message

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )


    with st.chat_message("user"):

        st.markdown(
            query
        )


    # Assistant response

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching policies and generating answer..."
        ):

            try:

                answer, docs = ask_policy_copilot(
                    query
                )


                st.markdown(
                    answer
                )


                # Retrieved chunks

                if docs:

                    with st.expander(
                        f"🔎 View Retrieved Policy Chunks ({len(docs)})"
                    ):

                        for index, doc in enumerate(
                            docs,
                            start=1
                        ):

                            source = clean_source(
                                doc.metadata.get(
                                    "source"
                                )
                            )


                            page = doc.metadata.get(
                                "page_label"
                            )


                            if page is None:

                                page = (
                                    doc.metadata.get(
                                        "page",
                                        0
                                    )
                                    + 1
                                )


                            st.markdown(
                                f"### Chunk {index}"
                            )


                            st.caption(
                                f"📄 {source}  •  Page {page}"
                            )


                            st.write(
                                doc.page_content
                            )


                            if index < len(docs):

                                st.divider()


                # Save assistant response

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "docs": docs
                    }
                )


            except Exception as e:

                st.error(
                    "Something went wrong while processing your question."
                )

                st.caption(
                    f"Technical details: {str(e)}"
                )