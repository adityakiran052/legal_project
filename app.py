# LAWScribe: AI-Powered Legal Document Analysis
# Technologies: NLP, RAG, FAISS, Mistral-7B
# Description:
# This system performs legal document summarization,
# precedent extraction, and question-answering using LLM.
import streamlit as st
import pandas as pd
import json
import torch
import os
import tempfile
import pdfplumber
import requests
import re
from typing import List

# LangChain and Hugging Face imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain_community.llms import HuggingFaceHub
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.chains.summarize import load_summarize_chain
from langchain_core.documents import Document


from law_analyzer import (
    extract_law_references,
    get_law_explainer_prompt,
    get_sentiment_analyzer_prompt,
)

# --- Authentication and API Setup ---
os.environ['HF_TOKEN'] = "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"
API_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"

# Use the InferenceClient directly for all API calls
from huggingface_hub import InferenceClient
client = InferenceClient(
    model=API_MODEL_ID,
    api_key=os.environ["HF_TOKEN"],
)

def llm_api_call(messages):
    """
    Makes an API call to the Hugging Face Inference API for text generation.
    Returns the generated text.
    """
    try:
        completion = client.chat.completions.create(
            model=API_MODEL_ID,
            messages=messages,
            stream=False,
        )
        return completion.choices[0].message.content
    except Exception as e:
        st.error(f"API Request Error: {e}")
        return "Sorry, there was an issue connecting to the API."

# --- PDF Parsing Logic ---
def parse_case(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return {'full_text': "", 'case_id': os.path.basename(pdf_path), 'petitioner_args': "", 'respondent_args': ""}

    petitioner_args_match = re.search(r"for the petitioner\.?(.*?)(?=for the respondent|JUDGMENT)", text, re.S | re.I)
    respondent_args_match = re.search(r"for the respondent\.?(.*?)(?=JUDGMENT|CONCLUSION|FINAL ORDER)", text, re.S | re.I)
    petitioner_args = petitioner_args_match.group(1).strip() if petitioner_args_match else "Arguments not found."
    respondent_args = respondent_args_match.group(1).strip() if respondent_args_match else "Arguments not found."

    return {
        'full_text': text,
        'case_id': os.path.basename(pdf_path),
        'petitioner_args': petitioner_args,
        'respondent_args': respondent_args
    }

@st.cache_resource
def load_vectorstore():
    st.info("Loading Vector Store...")
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cuda'}
    )
    faiss_index_path = "faiss_legal_index"
    if not os.path.exists(faiss_index_path):
        st.error("FAISS index not found. Please run `rag_pipeline.py` first to build the index.")
        return None
    vectorstore = FAISS.load_local(faiss_index_path, embedding_model, allow_dangerous_deserialization=True)
    st.success("✅ FAISS index loaded successfully.")
    return vectorstore

st.title("👨‍⚖️ AI for Legal Document Analysis (API)")
st.subheader("Your AI Assistant for Legal Document Summarization and Case Prediction")

vectorstore = load_vectorstore()
if not vectorstore:
    st.stop()

st.sidebar.header("Customizable Output")
output_mode = st.sidebar.radio(
    "Select your perspective:",
    ("Client Mode", "Lawyer Mode", "Judge Mode")
)

# Initialize session state variables
if 'full_text' not in st.session_state:
    st.session_state.full_text = None
if 'parsed_data' not in st.session_state:
    st.session_state.parsed_data = None
if 'uploaded_file_name' not in st.session_state:
    st.session_state.uploaded_file_name = None

# --- PDF Uploader ---
st.header("Upload a Legal Document")
uploaded_file = st.file_uploader("Upload a legal document (PDF)", type="pdf")

if uploaded_file and uploaded_file.name != st.session_state.uploaded_file_name:
    with st.spinner("Processing PDF..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        parsed_data = parse_case(tmp_path)
        os.remove(tmp_path)
        
        st.session_state.full_text = parsed_data.get('full_text', "")
        st.session_state.parsed_data = parsed_data
        st.session_state.uploaded_file_name = uploaded_file.name
        st.success("PDF processed successfully! You can now analyze the document.")

st.divider()

# --- Main App Features ---
if st.session_state.full_text:
    
    # 1. Legal Document Summarization
    st.header("1. Legal Document Summarization")
    if st.button("Generate Summary"):
        with st.spinner("Generating summary..."):
            full_text = st.session_state.full_text
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
            docs = text_splitter.create_documents([full_text])
            
            summary_instructions = ""
            if output_mode == "Client Mode": 
                summary_instructions = "Explain this judgment simply, focusing on the dispute, court's final decision, and practical outcome. Use bullet points."
            elif output_mode == "Lawyer Mode": 
                summary_instructions = "Provide a detailed, in-depth summary for a legal professional. Focus on the core legal issues, arguments from both sides, and relevant precedents. Use bullet points."
            elif output_mode == "Judge Mode": 
                summary_instructions = "Summarize the key precedents, relevant facts, and final judgment in a concise, unbiased manner. Ensure an objective tone and cite sources if available."

            map_prompt_template = "[INST] The following is a part of a legal document. Summarize it to extract the main points.\nContext: {text}\nSummary:\n[/INST]"
            map_prompt = PromptTemplate(template=map_prompt_template, input_variables=["text"])
            
            combine_prompt_template = f"""[INST] The following is a set of summaries of a legal document. Combine them into a single, comprehensive summary based on the following instructions:
Instructions: {summary_instructions}
Summaries: {{text}}
[/INST]"""
            combine_prompt = PromptTemplate(template=combine_prompt_template, input_variables=["text"])
            
            summary_chunks = []
            for doc in docs:
                chunk_summary_prompt = map_prompt.format(text=doc.page_content)
                summary_chunks.append(chunk_summary_prompt)

            final_summary_prompt = combine_prompt.format(text=" ".join(summary_chunks))
            final_summary = llm_api_call([{"role": "user", "content": final_summary_prompt}])
            
            st.success("Summary Generated!")
            st.write(final_summary)
            # Show relevant source documents
            references = extract_law_references(st.session_state.full_text)
            retriever = vectorstore.as_retriever()
            retrieved_docs = retriever.get_relevant_documents(references[0]) if references else []
            with st.expander("See Source Documents"):
                st.write([doc.metadata['source'] for doc in retrieved_docs])

    st.divider()

    # 2. Law Reference Extractor
    st.header("2. Law Reference Extractor")
    if st.button("Extract Law References"):
        with st.spinner("Extracting and explaining legal references..."):
            references = extract_law_references(st.session_state.full_text)
            if references:
                st.success("Found the following legal references:")
                for ref in references:
                    st.write(f"**- {ref}**")
            else:
                st.info("No legal references found in the document.")

    st.divider()

    # 3. Sentiment & Argument Strength Analyzer
    st.header("3. Sentiment & Argument Strength Analyzer")
    if st.button("Analyze Arguments"):
        pet_args = st.session_state.parsed_data.get('petitioner_args', "Arguments not found.")
        res_args = st.session_state.parsed_data.get('respondent_args', "Arguments not found.")
        if pet_args != "Arguments not found." and res_args != "Arguments not found.":
            with st.spinner("Analyzing arguments..."):
                analysis_prompt = get_sentiment_analyzer_prompt(pet_args, res_args)
                analysis = llm_api_call([{"role": "user", "content": analysis_prompt}])
                st.success("Argument Analysis Complete!")
                st.write(analysis)
        else:
            st.info("Arguments could not be extracted from the document for analysis.")

    st.divider()

# 4. Legal Chatbot Assistant
st.header("Legal Chatbot Assistant")
st.write("Ask a question about the cases in our historical database.")

rag_prompt_template = """[INST] You are an AI assistant for Indian legal research. Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Context: {context}
Question: {question}
[/INST]"""
rag_prompt = PromptTemplate.from_template(rag_prompt_template)
question = st.text_input("Enter your question:", "What was the main legal principle established in cases related to preventive detention in the 1950s?")

if st.button("Get Answer"):
    if question:
        with st.spinner("Searching database and generating answer..."):
            retriever = vectorstore.as_retriever()
            retrieved_docs = retriever.get_relevant_documents(question)
            context = "\n\n".join([doc.page_content for doc in retrieved_docs])
            full_prompt = rag_prompt.format(context=context, question=question)

            answer = llm_api_call([{"role": "user", "content": full_prompt}])
            st.success("Answer Generated!")
            st.write(answer)
            with st.expander("See Source Documents"):
                st.write([doc.metadata['source'] for doc in retrieved_docs])
    else: st.warning("Please enter a question.")