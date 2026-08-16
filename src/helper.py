import os
import uuid
from typing import List
from dotenv import load_dotenv

# Modern LangChain Imports
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables (API Keys)
load_dotenv()

# --- 1. DATA LOADING ---
def load_docs(data_path: str) -> List[Document]:
    """Extracts text from all PDF and MD files in a directory."""
    documents = []
    
    # Load PDFs
    if any(f.endswith('.pdf') for f in os.listdir(data_path) if os.path.isfile(os.path.join(data_path, f))):
        pdf_loader = DirectoryLoader(
            data_path, 
            glob="*.pdf", 
            show_progress=True, 
            loader_cls=PyPDFLoader
        )
        documents.extend(pdf_loader.load())
        
    # Load MDs (if any, as per capstone recommended structure)
    if any(f.endswith('.md') for f in os.listdir(data_path) if os.path.isfile(os.path.join(data_path, f))):
        md_loader = DirectoryLoader(
            data_path,
            glob="*.md",
            show_progress=True,
            loader_cls=TextLoader
        )
        documents.extend(md_loader.load())
        
    return documents

# --- 2. DATA CLEANING ---
def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """Removes heavy metadata to keep the vector store lightweight, and adds document name."""
    minimal_docs = []
    for doc in docs:
        source = doc.metadata.get("source", "")
        basename = os.path.basename(source) if source else "unknown"
        minimal_doc = Document(
            page_content=doc.page_content,
            metadata={
                "source": source,
                "document": basename,
                "title": basename.replace(".md", "").replace(".pdf", "").title()
            }
        )
        minimal_docs.append(minimal_doc)
    return minimal_docs

# --- 3. DATA SPLITTING ---
def text_split(minimal_docs: List[Document]) -> List[Document]:
    """Splits documents into smaller chunks for better AI context."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, 
        chunk_overlap=100  # Updated overlap to 100 as per best practices
    )
    text_chunks = splitter.split_documents(minimal_docs)
    
    # Add unique chunk IDs and section info
    for i, chunk in enumerate(text_chunks):
        chunk.metadata["chunk_id"] = f"{chunk.metadata.get('document', 'doc')}_{i:04d}"
        # Basic section extraction if it's markdown-like
        first_line = chunk.page_content.split('\n')[0]
        if first_line.startswith('#'):
            chunk.metadata["section"] = first_line.replace('#', '').strip()
        else:
            chunk.metadata["section"] = "General"
            
    return text_chunks

# --- 4. EMBEDDINGS ---
def download_embeddings():
    """Downloads the HuggingFace model for vector conversion."""
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings
