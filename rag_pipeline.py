# rag_pipeline.py (API Version)

import pandas as pd
import json
import torch
import os
import shutil
import tempfile
import pdfplumber

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from huggingface_hub import InferenceClient

# --- The Inference Client does not need local model loading ---
# We will use this client for the final answer generation.
# No need for AutoModelForCausalLM or quantization here.
os.environ['HF_TOKEN'] = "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"
llm_client = InferenceClient(
    model="mistralai/Mistral-7B-Instruct-v0.2",
    token=os.environ['HF_TOKEN']
)

# --- 2. Load and Chunk Your Legal Dataset from Drive ---
print("\nLoading and chunking legal case data from Google Drive...")
jsonl_path = "all_supreme_court_cases.jsonl" 
data = []
try:
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
except FileNotFoundError:
    print(f"Error: {jsonl_path} not found. Please check your Drive path.")
    exit()

df = pd.DataFrame(data)
df = df.dropna(subset=['full_text']).reset_index(drop=True)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

chunks = []
for index, row in df.iterrows():
    docs = text_splitter.create_documents(
        [row['full_text']],
        metadatas=[{'source': f"{row['case_id']}", 'year': row.get('year', 'Unknown')}] # * len(text_splitter.split_text(row['full_text']))
    )
    chunks.extend(docs)

print(f"✅ Created {len(chunks)} document chunks from {len(df)} cases.")


# --- 3. Create Embeddings and Build a FAISS Vector Store ---
faiss_index_path = "faiss_legal_index"
if os.path.exists(faiss_index_path):
    print(f"Old index found at {faiss_index_path}. Deleting to rebuild on GPU...")
    shutil.rmtree(faiss_index_path)

print("\nFAISS index not found. Creating embeddings and building new index on GPU...")
# The embedding model is still local, but we'll tell it to use the GPU for speed
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cuda'}
)
vectorstore = FAISS.from_documents(chunks, embedding_model)
vectorstore.save_local(faiss_index_path)
print("✅ FAISS index created and saved successfully on GPU!")

# --- 4. The rest of the RAG pipeline is simplified for API use ---
print("\nInference API version of RAG pipeline is ready. Run app.py to use it.")