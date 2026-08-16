import json
import os
from typing import Dict, Any

class MetricsTracker:
    def __init__(self):
        self.log_file = "logs/medai.jsonl"
        
    def get_metrics(self) -> Dict[str, Any]:
        """Calculates basic metrics from the log file."""
        metrics = {
            "total_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "average_latency_ms": 0,
            "average_retrieval_count": 0,
            "unsupported_questions": 0
        }
        
        if not os.path.exists(self.log_file):
            return metrics
            
        total_latency = 0
        total_retrieval_count = 0
        
        try:
            with open(self.log_file, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        metrics["total_queries"] += 1
                        
                        if entry.get("success"):
                            metrics["successful_queries"] += 1
                        else:
                            metrics["failed_queries"] += 1
                            if entry.get("failure_reason") == "UNSUPPORTED_QUESTION":
                                metrics["unsupported_questions"] += 1
                                
                        total_latency += entry.get("latency_ms", 0)
                        total_retrieval_count += entry.get("retrieval_count", 0)
                        
                    except json.JSONDecodeError:
                        continue
                        
            if metrics["total_queries"] > 0:
                metrics["average_latency_ms"] = round(total_latency / metrics["total_queries"], 2)
                metrics["average_retrieval_count"] = round(total_retrieval_count / metrics["total_queries"], 2)
                
            return metrics
        except Exception as e:
            print(f"Error reading metrics: {e}")
            return metrics

metrics_tracker = MetricsTracker()
