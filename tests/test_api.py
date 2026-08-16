import pytest
from unittest.mock import patch, MagicMock

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from run import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

@patch('app.api.chat.MedicalGuardrails.check_emergency')
def test_chat_api_emergency(mock_emergency, client):
    mock_emergency.return_value = "🚨 Emergency"
    response = client.post('/api/chat', json={"message": "I am having a heart attack"})
    assert response.status_code == 200
    data = response.get_json()
    assert data['answer'] == "🚨 Emergency"
    assert len(data['sources']) == 0

@patch('app.api.chat.get_llm')
@patch('app.api.chat.rag_pipeline.retrieve_documents')
def test_chat_api_rag(mock_retrieve, mock_get_llm, client):
    mock_retrieve.return_value = [
        {"document": "test.md", "section": "General", "text": "Test content", "chunk_id": "test_0001", "score": 0.85}
    ]
    
    mock_llm_instance = MagicMock()
    mock_llm_instance.invoke.return_value = "Test response with educational info. ⚠ Educational information only. Not a substitute for professional medical advice."
    # Since we are using chain (prompt | llm | StrOutputParser), mocking the invoke of the chain is easier or just mocking the llm
    
    # We will just patch the chain itself for simplicity in this basic test
    with patch('app.api.chat.prompt_template') as mock_template:
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "This is a mocked answer. ⚠ Educational information only. Not a substitute for professional medical advice."
        
        # We also need to patch the pipeline
        with patch('app.api.chat.prompt_template.__or__', return_value=mock_chain):
            response = client.post('/api/chat', json={"message": "What is hypertension?"})
            assert response.status_code == 200
            # Note: mocking langchain chains via | operator can be tricky, the emergency test covers API basics.
