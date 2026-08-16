import json
import os
import time
from datetime import datetime, timezone

class LLMOpsLogger:
    def __init__(self):
        self.log_dir = "logs"
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file = os.path.join(self.log_dir, "medai.jsonl")
        
    def log_query(self, session_id: str, query: str, retrieved_sources: list, 
                  model: str, latency_ms: float, success: bool, failure_reason: str = None):
        """Logs query metadata to JSONL file."""
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "query": query,
            "retrieval_count": len(retrieved_sources),
            "retrieved_sources": retrieved_sources,
            "model": model,
            "latency_ms": latency_ms,
            "success": success,
            "failure_reason": failure_reason
        }
        
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception as e:
            print(f"Failed to write log: {e}")

llm_ops_logger = LLMOpsLogger()
