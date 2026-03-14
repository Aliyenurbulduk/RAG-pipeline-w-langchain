"""
Data processing module for the RAG pipeline.
Loads PDF documents, splits them into manageable chunks, 
and creates a vectorized ChromaDB database for efficient retrieval.
"""
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

def process_documents(pdf_path: str, persist_directory: str = "./chroma_db"):
    """
    Load a PDF, split into chunks, embed, and store in a local ChromaDB instance.
    
    Args:
        pdf_path: Path to the source PDF document.
        persist_directory: Local path to store the serialized ChromaDB.
    """
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = text_splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=persist_directory
    )
    
    print(f"Vector Database created successfully at '{persist_directory}' with {len(chunks)} chunks.")

if __name__ == "__main__":
    process_documents("data/sample_document.pdf")