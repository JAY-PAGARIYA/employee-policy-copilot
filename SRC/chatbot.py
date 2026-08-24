from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


# ==========================
# EMBEDDINGS
# ==========================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================
# VECTOR DATABASE
# ==========================

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)


# ==========================
# RETRIEVER
# ==========================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# ==========================
# LLM
# ==========================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0,
    max_retries=5
)


# ==========================
# CHAT
# ==========================

while True:

    query = input("\nAsk your Employee Policy question: ")

    if query.lower() == "exit":
        break

    # Retrieve relevant chunks
    docs = retriever.invoke(query)

    # Create context
    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    # Prompt
    prompt = f"""
You are an Employee Policy Copilot for TechV-Flash.

Answer the question using ONLY the provided policy context.

Rules:
- Do not invent information.
- Do not make assumptions.
- If the answer is not present in the context, say:
  "I could not find this information in the provided company policies."
- Keep the answer clear and concise.
- Preserve exact numbers, dates and conditions.

Policy Context:
{context}

Employee Question:
{query}

Answer:
"""

    # Generate answer
    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)
    print(response.text)