import os
from db_config import get_or_create_vectorstore
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Context injection template
RAG_PROMPT = """Answer the question based strictly on the context below. 
If the answer cannot be found in the context, say "I don't have enough context to answer that."

Context:
{context}

Question: {question}

Answer:"""

def build_rag_chain(vectorstore, k: int = 3):
    """Integrates Retriever + LLM Prompt Chain."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever

def run_query(query: str, vectorstore, k: int = 3, show_sources: bool = True):
    chain, retriever = build_rag_chain(vectorstore, k=k)

    print(f"\n==========================================")
    print(f"QUERY: {query} (Top-K={k})")
    print(f"==========================================")

    # Bonus: Display retrieved chunks
    if show_sources:
        sources = retriever.invoke(query)
        print("\n--- RETRIEVED CHUNKS ---")
        for i, doc in enumerate(sources, 1):
            print(f"[{i}] {doc.page_content.strip()}\n")

    response = chain.invoke(query)
    print("--- AI RESPONSE ---")
    print(response)

if __name__ == "__main__":
    # Initialize DB with local sample.pdf
    db = get_or_create_vectorstore("sample.pdf")

    # Interactive test
    run_query("What are the primary findings in the document?", db, k=2)
