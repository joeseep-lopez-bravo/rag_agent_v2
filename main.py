# main.py
import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import init_csv_vectorstore, add_pdf_to_vectorstore

# -------------------------
# Configuración de la app
# -------------------------
st.set_page_config(page_title="Demo RAG con Ollama", layout="centered")
st.title("🧠 Demo RAG con Ollama + Chroma + Streamlit")
st.write("Simulación: primero LLM puro, luego preguntas con PDFs agregados al RAG.")

# -------------------------
# LLM puro
# -------------------------
llm = OllamaLLM(model="llama3.2")
template = """You are an expert assistant.
Context: {context}
Question: {question}"""
prompt = ChatPromptTemplate.from_template(template)
llm_chain = prompt | llm

# -------------------------
# Estado de RAG
# -------------------------
if "retriever" not in st.session_state:
    st.session_state.retriever = init_csv_vectorstore()
    st.session_state.rag_ready = False

# -------------------------
# Subir PDF
# -------------------------
uploaded_file = st.file_uploader("Sube un PDF para agregar al RAG", type=["pdf"])
if uploaded_file:
    st.session_state.retriever = add_pdf_to_vectorstore(uploaded_file)
    st.session_state.rag_ready = True
    st.success(f"PDF '{uploaded_file.name}' procesado y agregado al RAG!")

# -------------------------
# Interfaz de preguntas
# -------------------------
st.subheader("🔎 Haz una pregunta:")
user_question = st.text_input("Escribe tu pregunta aquí")

if st.button("Enviar") and user_question.strip() != "":
    with st.spinner("Procesando pregunta..."):
        context = ""
        if st.session_state.rag_ready and st.session_state.retriever:
            context = st.session_state.retriever.invoke(user_question)
        result = llm_chain.invoke({"context": context, "question": user_question})
    st.subheader("📌 Respuesta:")
    st.write(result)
