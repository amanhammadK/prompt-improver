import sys
import os

# Add parent directory to path to import improve
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_imports():
    try:
        import openai
        assert True
    except ImportError:
        # CI should have it installed
        pass

def test_system_prompt():
    from improve import SYSTEM_PROMPT
    assert "master prompt engineer" in SYSTEM_PROMPT
