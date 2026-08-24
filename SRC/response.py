from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding Model Loaded")

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

print("Vector Database Loaded Successfully!")

query = input("\nAsk your Employee Policy question: ")

results = vectorstore.similarity_search(
    query,
    k=3
)

print("RELEVANT POLICY INFORMATION")

for i, doc in enumerate(results):

    print(f"\n--- Result {i + 1} ---")

    print("\nContent:")
    print(doc.page_content)

    print("\nSource:")
    print(doc.metadata.get("source"))

    print("Page:")
    print(doc.metadata.get("page"))
