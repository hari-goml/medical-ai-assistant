import os
import shutil
from dotenv import load_dotenv
from src.helper import load_docs, filter_to_minimal_docs, text_split, download_embeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma")
DATA_PATH = "data/"

def main():
    print("Loading documents...")
    extracted_data = load_docs(data_path=DATA_PATH)
    if not extracted_data:
        print(f"No documents found in {DATA_PATH}. Please add some PDFs or MD files.")
        return
        
    print(f"Loaded {len(extracted_data)} documents.")
    
    print("Cleaning and filtering metadata...")
    filter_data = filter_to_minimal_docs(extracted_data)
    
    print("Chunking documents...")
    text_chunks = text_split(filter_data)
    print(f"Created {len(text_chunks)} chunks.")
    
    print("Initializing embeddings...")
    embeddings = download_embeddings()

    # Clear existing DB
    if os.path.exists(CHROMA_PATH):
        print(f"Clearing existing Chroma DB at {CHROMA_PATH}...")
        shutil.rmtree(CHROMA_PATH)
        
    print("Creating Chroma DB and inserting vectors...")
    vector_store = Chroma.from_documents(
        documents=text_chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    
    print(f"Success! Your medical knowledge base is now live in ChromaDB at {CHROMA_PATH}.")

if __name__ == "__main__":
    main()
