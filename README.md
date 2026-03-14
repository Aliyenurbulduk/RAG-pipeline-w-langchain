# RAG-pipeline-w-langchain

This repository contains a modular and secure Retrieval-Augmented Generation (RAG) pipeline. It enables a Large Language Model (LLM) to answer questions based on a specific, local PDF document, effectively minimizing LLM hallucinations and grounding responses in provided context.

## 🛠️ Tech Stack & Architecture
* **Orchestration Framework:** LangChain (Using modern LCEL architecture)
* **Vector Database:** ChromaDB
* **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
* **Large Language Model:** Zephyr-7B-Beta (via Hugging Face API / `ChatHuggingFace` wrapper)
* **Security:** Environment variable isolation using `python-dotenv`

## 📁 Project Structure
```text
rag_project/
├── data/
│   └── sample_document.pdf      # Place your target PDF here
├── 1_data_processing.py         # Script to chunk and vectorize the document
├── 2_retrieval_generation.py    # Script to run the QA chain with the LLM
├── requirements.txt             # Project dependencies
├── .env                         # (Ignored) Hugging Face API keys
└── .gitignore                   # Git ignore rules
