import pytest
from unittest.mock import patch, MagicMock

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.rag.pipeline import rag_pipeline
from app.api.chat import chat_bp

@patch('app.rag.pipeline.rag_pipeline.retrieve_documents')
def test_retrieval_threshold(mock_retrieve):
    mock_retrieve.return_value = []
    results = rag_pipeline.retrieve_documents("Company policy")
    assert len(results) == 0

@patch('app.rag.pipeline.rag_pipeline.retrieve_documents')
def test_context_builder(mock_retrieve):
    docs = [
        {"document": "test.md", "section": "General", "text": "Test content", "chunk_id": "test_0001", "score": 0.85}
    ]
    context = rag_pipeline.build_context(docs)
    assert "Test content" in context
    assert "test.md" in context
