# RAG Chatbot

A production-ready Retrieval-Augmented Generation (RAG) pipeline built using Python, LangChain, ChromaDB, and OpenAI. This chatbot answers user queries strictly based on knowledge retrieved from local documents (`sample.pdf`), preventing generic AI hallucinations.

## Features
- **Document Chunking & Vector Search:** Uses `RecursiveCharacterTextSplitter` and ChromaDB to chunk and index vector embeddings.
- **Context Injection:** Formats retrieved document context directly into system prompts before sending requests to the LLM.
- **Strict Grounding:** Constrains response generation strictly to provided context.
- **Source Inspection (Bonus):** Displays retrieved document chunks alongside the LLM's final response for accuracy auditing.
- **Top-K Tuning (Bonus):** Demonstrates impact of varying retrieval depths ($K=1, 2, 3$).

---

## Project Structure

```text
├── .gitignore          # Excludes environment variables, virtual environments, and vector store DBs
├── README.md           # Project documentation
├── requirements.txt    # Project dependencies
├── db_config.py        # ChromaDB setup and vector store initialization
└── main.py             # RAG chain logic, context injection, and CLI execution
