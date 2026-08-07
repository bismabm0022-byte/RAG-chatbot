import os
from typing import List
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ==========================================
# 1. SETUP & DOCUMENT LOADING
# ==========================================
def setup_vector_store(sample_docs_path: str = "sample_data.txt") -> Chroma:
    """Loads text documents, chunks them, generates embeddings, and stores in ChromaDB."""
    
    # Create sample text file if it doesn't exist
    if not os.path.exists(sample_docs_path):
        with open(sample_docs_path, "w", encoding="utf-8") as f:
            f.write(
                "Project Alpha is a internal cloud initiative started in 2024. "
                "Its primary objective is to migrate on-premise databases to AWS. "
                "The project lead is Sarah Connor, and the budget is $1.2M. "
                "Deployment is scheduled for Q4 2025.\n\n"
                "Project Beta focuses on AI-driven customer support. "
                "It uses LLMs fine-tuned on company knowledge bases. "
                "The team lead is Alex Rivera, and testing begins in Q2 2026."
            )

    loader = TextLoader(sample_docs_path)
    documents = loader.load()

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)

    # Embed and index into ChromaDB
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="rag_knowledge_base"
    )
    return vectorstore


# ==========================================
# 2. PROMPT TEMPLATE & RAG PIPELINE
# ==========================================
RAG_PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question based ONLY on the provided context below.
If the answer cannot be found in the context, respond with: "I don't have enough context to answer that."

Context:
{context}

Question: {question}

Answer:"""

def build_rag_chain(vectorstore: Chroma, k: int = 3):
    """Builds an end-to-end RAG chain using the specified Top-K retriever."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain, retriever


# ==========================================
# 3. INTERACTIVE CHATBOT & BONUS FEATURES
# ==========================================
def query_chatbot(query: str, vectorstore: Chroma, k: int = 2, show_sources: bool = True):
    """Executes the query, prints retrieved chunks (Bonus), and outputs the grounded response."""
    rag_chain, retriever = build_rag_chain(vectorstore, k=k)

    print(f"\n==========================================")
    print(f"USER QUERY: {query} (Top-K={k})")
    print(f"==========================================")

    # Bonus: Retrieve & Display Chunks
    if show_sources:
        retrieved_docs = retriever.invoke(query)
        print("\n--- RETRIEVED CHUNKS ---")
        for idx, doc in enumerate(retrieved_docs, 1):
            print(f"[{idx}] {doc.page_content.strip()}")

    # Generate Response
    response = rag_chain.invoke(query)
    print("\n--- AI GROUNDED RESPONSE ---")
    print(response)
    print("-" * 42)


# ==========================================
# 4. EXECUTION & TESTING
# ==========================================
if __name__ == "__main__":
    # Initialize DB
    vector_db = setup_vector_store()

    # Test 1: Grounded question about Project Alpha
    query_chatbot("Who leads Project Alpha and what is its budget?", vector_db, k=2)

    # Test 2: Grounded question about Project Beta
    query_chatbot("When does testing begin for Project Beta?", vector_db, k=2)

    # Test 3: Un-grounded question (Edge case)
    query_chatbot("What is the capital of France?", vector_db, k=2)

    # Bonus Test: Top-K Comparison
    print("\n\n=== BONUS: TOP-K COMPARISON EXPERIMENT ===")
    test_q = "Summarize all projects mentioned."
    print("\n>>> Testing Top-K = 1:")
    query_chatbot(test_q, vector_db, k=1, show_sources=False)

    print("\n>>> Testing Top-K = 3:")
    query_chatbot(test_q, vector_db, k=3, show_sources=False)
