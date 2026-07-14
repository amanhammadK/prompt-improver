import sys
import os
import importlib
from unittest.mock import MagicMock, patch
import pytest

# Insert root path in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Pre-mock standard modules like 'openai', 'langchain'
MOCK_MODULES = ['openai', 'langchain']
for mod in MOCK_MODULES:
    sys.modules[mod] = MagicMock()

def safe_import(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        missing = e.name
        if not missing:
            parts = str(e).split("'")
            if len(parts) > 1:
                missing = parts[1]
        sys.modules[missing] = MagicMock()
        return importlib.import_module(module_name)

improve = safe_import('improve')

def test_module_loaded():
    assert improve is not None

def test_main_success(capsys, monkeypatch):
    mock_openai_client = MagicMock()
    mock_openai_client.chat.completions.create.return_value.choices = [
        MagicMock(message=MagicMock(content="An LLM-optimized masterpiece"))
    ]
    
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-12345")
    monkeypatch.setattr(sys, "argv", ["improve.py", "my weak prompt"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    
    with patch("improve.OpenAI", return_value=mock_openai_client):
        improve.main()
        
    captured = capsys.readouterr()
    assert "An LLM-optimized masterpiece" in captured.out

def test_main_no_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["improve.py", "my weak prompt"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    
    with pytest.raises(SystemExit) as exc_info:
        improve.main()
    assert "OPENAI_API_KEY environment variable not set" in str(exc_info.value)
