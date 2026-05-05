import streamlit as st
import google.generativeai as genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
import os

# --- 1. SETUP ---
st.set_page_config(page_title="Class 8 Super AI", page_icon="🇧🇩")
st.title("📚 Class 8 NCTB Expert AI")

api_key = st.sidebar.text_input("Enter Gemini API Key:", type="password")

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key
    
    # --- 2. UPLOAD & BRAIN ---
    uploaded_file = st.sidebar.file_uploader("Upload Class 8 NCTB PDF", type="pdf")

    if uploaded_file:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        with st.spinner("AI is reading the textbook..."):
            loader = PyPDFLoader("temp.pdf")
            docs = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            splits = text_splitter.split_documents(docs)
            
            # Using Google's free embedding model
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
            
            # Setup the Brain
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)
            qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever())
            st.sidebar.success("Ready! Ask anything.")

        # --- 3. CHAT ---
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for msg in st.session_state.messages:
            st.chat_message(msg["role"]).write(msg["content"])

        if prompt := st.chat_input("Ex: How does photosynthesis work?"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.chat_message("user").write(prompt)
            
            # The secret "Super Teacher" prompt
            instruction = f"Context: Bangladeshi Class 8 NCTB 2026 Syllabus. Question: {prompt}. Answer in clear Bangla (with English terms in brackets if needed). Show step-by-step logic."
            
            response = qa_chain.invoke(instruction)
            answer = response["result"]
            
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.chat_message("assistant").write(answer)
else:
    st.warning("Please enter your Gemini API Key in the sidebar to start.")
