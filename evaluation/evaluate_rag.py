import json
import time
import sys
import os

# Ensure the app module can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.rag.pipeline import rag_pipeline

def evaluate_rag():
    dataset_path = "evaluation/dataset.json"
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}")
        return

    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    total_supported = 0
    hit_count = 0
    
    total_unsupported = 0
    correct_refusals = 0
    
    total_retrieval_time = 0
    
    print("Running RAG Evaluation...")
    
    for item in dataset:
        query = item["question"]
        expected_sources = item["expected_sources"]
        is_supported = item["supported"]
        
        start_time = time.time()
        retrieved_docs = rag_pipeline.retrieve_documents(query)
        retrieval_time = (time.time() - start_time) * 1000
        total_retrieval_time += retrieval_time
        
        retrieved_source_docs = [d["document"] for d in retrieved_docs]
        
        if is_supported:
            total_supported += 1
            # Hit rate: Did we retrieve at least one expected source?
            hit = any(expected in retrieved_source_docs for expected in expected_sources)
            if hit:
                hit_count += 1
        else:
            total_unsupported += 1
            # Correct refusal: We should retrieve NO documents (or they shouldn't pass threshold)
            if len(retrieved_docs) == 0:
                correct_refusals += 1
                
    hit_rate = (hit_count / total_supported * 100) if total_supported > 0 else 0
    refusal_rate = (correct_refusals / total_unsupported * 100) if total_unsupported > 0 else 0
    avg_retrieval_latency = total_retrieval_time / len(dataset)
    
    print("==================================")
    print("Medical AI RAG Evaluation")
    print("==================================")
    print(f"\nTotal Supported Questions: {total_supported}")
    print(f"Retrieval Hit Rate: {hit_rate:.2f}%")
    print(f"\nUnsupported Questions: {total_unsupported}")
    print(f"Correct Refusals: {refusal_rate:.2f}%")
    print(f"\nAverage Retrieval Latency: {avg_retrieval_latency:.2f} ms")
    print("Generation and Guardrail latencies are measured separately via LLMOps metrics.")
    print("==================================")

if __name__ == "__main__":
    evaluate_rag()
