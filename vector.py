# vector.py
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
import tempfile


DB_LOCATION = "./chrome_langchain_db"

def init_csv_vectorstore(csv_path="realistic_restaurant_reviews.csv"):
    df = pd.read_csv(csv_path)
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    add_documents = not os.path.exists(DB_LOCATION)

    vector_store = Chroma(
        collection_name="restaurant_reviews",
        persist_directory=DB_LOCATION,
        embedding_function=embeddings
    )

    if add_documents:
        documents = []
        ids = []
        for i, row in df.iterrows():
            doc = Document(
                page_content=row["Title"] + " " + row["Review"],
                metadata={"rating": row["Rating"], "date": row["Date"]},
                id=str(i)
            )
            documents.append(doc)
            ids.append(str(i))
        vector_store.add_documents(documents=documents, ids=ids)

    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    return retriever


def add_pdf_to_vectorstore(uploaded_file):
    # Guardar PDF en un archivo temporal
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # Cargar PDF desde path temporal
    loader = PyPDFLoader(tmp_path)
    pages = loader.load()

    docs = [
        Document(page_content=p.page_content, metadata={"source": uploaded_file.name, "page": i})
        for i, p in enumerate(pages)
    ]

    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    vector_store = Chroma(
        collection_name="pdf_docs",
        persist_directory="./chrome_langchain_db",
        embedding_function=embeddings
    )
    vector_store.add_documents(docs)
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    return retriever
