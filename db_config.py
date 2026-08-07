import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_PATH = "./chroma_db"

def get_or_create_vectorstore(pdf_path: str = "sample.pdf") -> Chroma:
    """Loads PDF document, creates vector embeddings, and initializes ChromaDB."""
    embeddings = OpenAIEmbeddings()

    # Reuse persistent storage if available
    if os.path.exists(CHROMA_PATH) and len(os.listdir(CHROMA_PATH)) > 0:
        return Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Please provide a valid PDF file at '{pdf_path}'")

    # Load and split PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)

    # Build and persist vector DB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_name="rag_knowledge_base"
    )
    return vectorstore
