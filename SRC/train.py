from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


load_dotenv()

loader= DirectoryLoader(
    "CORPUS",
    glob="*.pdf",
    loader_cls=PyPDFLoader
)

docs= loader.load()

print(f"Total Documents Loaded: {len(docs)}")

print("\nFirst Document Content:\n")
print(docs[0].page_content[:1000])


# First document ki metadata check
print("\nFirst Document Metadata:\n")
print(docs[0].metadata)

splitter=RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=150
)

chunks=splitter.split_documents(docs)
print(f"Total chunks created: {len(chunks)}")

print("\nSample Chunk:\n")
print(chunks[0].page_content)

print("\nSample Metadata:\n")
print(chunks[0].metadata)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding Model Loaded")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)

print("Vector Database Created Successfully!")