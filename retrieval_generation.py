"""
Retrieval and Generation module for the RAG pipeline.
Establishes a connection to the local ChromaDB and pairs it with 
a HuggingFace LLM using LangChain Expression Language (LCEL) 
to answer queries based on the retrieved context.
"""
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def format_docs(docs):
    """Format retrieved document chunks into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

def setup_rag_chain(persist_directory: str = "./chroma_db", k_retrievals: int = 3):
    """
    Initialize the RAG pipeline components and return the LCEL chain.
    """
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": k_retrievals})

    llm = HuggingFaceEndpoint(
        repo_id="HuggingFaceH4/zephyr-7b-beta",
        max_new_tokens=512,
        temperature=0.1,
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
    )
    chat_llm = ChatHuggingFace(llm=llm)

    template = """Use the following context to answer the question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

--- CONTEXT ---
{context}
---------------

Question: {question}

Answer:"""
    prompt = PromptTemplate.from_template(template)

    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | chat_llm
        | StrOutputParser()
    )
    
    return qa_chain

if __name__ == "__main__":
    print("Initializing RAG Pipeline...")
    qa_chain = setup_rag_chain()
    
    query = "What is the main topic of this document?"
    print(f"Query: {query}\nGenerating response...")
    
    response = qa_chain.invoke(query)
    
    print("\n--- AI RESPONSE ---")
    print(response.strip())