import os
from typing import List, Dict, Any
from langchain_chroma import Chroma
from src.helper import download_embeddings

class RAGPipeline:
    def __init__(self):
        self.chroma_path = os.getenv("CHROMA_PATH", "./data/chroma")
        self.top_k = int(os.getenv("TOP_K", "4"))
        self.threshold = float(os.getenv("RETRIEVAL_THRESHOLD", "0.30"))
        
        self.embeddings = download_embeddings()
        self.vector_store = Chroma(
            persist_directory=self.chroma_path,
            embedding_function=self.embeddings
        )
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k}
        )

    def retrieve_documents(self, query: str) -> List[Dict[str, Any]]:
        """Retrieves documents with a similarity threshold check."""
        try:
            # We use similarity_search_with_relevance_scores to get scores
            results = self.vector_store.similarity_search_with_relevance_scores(
                query, k=self.top_k
            )
            
            # Format results and filter by threshold
            valid_results = []
            for doc, score in results:
                # Some embedding models / distance metrics give lower is better, Chroma usually gives similarity or distance
                # Langchain similarity_search_with_relevance_scores tries to normalize to 0-1 where 1 is identical.
                if score >= self.threshold:
                    valid_results.append({
                        "text": doc.page_content,
                        "document": doc.metadata.get("document", "Unknown"),
                        "section": doc.metadata.get("section", "General"),
                        "chunk_id": doc.metadata.get("chunk_id", "unknown"),
                        "score": round(score, 4)
                    })
            return valid_results
        except Exception as e:
            import traceback
            traceback.print_exc()
            return []

    def build_context(self, docs: List[Dict[str, Any]]) -> str:
        """Assembles context string from retrieved documents."""
        if not docs:
            return ""
        
        context_parts = []
        for d in docs:
            context_parts.append(f"--- Document: {d['document']}, Section: {d['section']} ---\n{d['text']}")
        return "\n\n".join(context_parts)

rag_pipeline = RAGPipeline()
