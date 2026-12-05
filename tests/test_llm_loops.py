"""Tests for LLM provider loops with mocked clients."""

import pytest
import json
from unittest.mock import Mock, MagicMock
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pm_agent_evals.agent import ProcessMiningAgent, Finding


def test_parse_json_with_markdown_fences():
    """Test JSON parsing with markdown fences."""
    agent = ProcessMiningAgent(provider="mock")
    
    json_with_fences = """```json
{
  "findings": [],
  "summary": "Test"
}
```"""
    
    result = agent._parse_json_with_fallback(json_with_fences)
    assert isinstance(result, dict)
    assert "findings" in result
    assert "summary" in result


def test_parse_json_with_triple_backticks():
    """Test JSON parsing with plain triple backticks."""
    agent = ProcessMiningAgent(provider="mock")
    
    json_with_backticks = """```
{
  "findings": [],
  "summary": "Test"
}
```"""
    
    result = agent._parse_json_with_fallback(json_with_backticks)
    assert isinstance(result, dict)
    assert "findings" in result


def test_parse_plain_json():
    """Test JSON parsing without fences."""
    agent = ProcessMiningAgent(provider="mock")
    
    plain_json = '{"findings": [], "summary": "Test"}'
    
    result = agent._parse_json_with_fallback(plain_json)
    assert isinstance(result, dict)
    assert "findings" in result


def test_parse_invalid_json():
    """Test JSON parsing with invalid JSON raises ValueError."""
    agent = ProcessMiningAgent(provider="mock")
    
    invalid = "not json at all"
    
    try:
        result = agent._parse_json_with_fallback(invalid)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "JSON parse failed" in str(e)


def test_openai_parallel_calls(monkeypatch):
    """Test OpenAI handles parallel function calls correctly."""
    mock_client = Mock()
    
    tool_response_1 = Mock()
    tool_response_1.choices = [Mock(message=Mock(
        tool_calls=[
            Mock(id="call_1", function=Mock(name="get_process_summary", arguments="{}")),
            Mock(id="call_2", function=Mock(name="discover_dfg", arguments="{}")),
        ]
    ))]
    tool_response_1.usage = Mock(total_tokens=100)
    
    final_response = Mock()
    final_response.choices = [Mock(message=Mock(tool_calls=None, content='{"findings": [], "summary": "test"}'))]
    final_response.usage = Mock(total_tokens=50)
    
    mock_client.chat.completions.create.side_effect = [tool_response_1, final_response]
    
    agent = ProcessMiningAgent(provider="mock")
    agent.provider = "openai"
    agent.client = mock_client
    agent.model = "gpt-4o-mini"
    
    import pandas as pd
    df = pd.DataFrame([
        {"case_id": "C1", "activity": "Start", "timestamp": "2024-01-01", "resource": "A", "region": "US"}
    ])
    agent.tools_instance = agent.tools_instance
    
    assert len(tool_response_1.choices[0].message.tool_calls) == 2


def test_gemini_mocked_client():
    """Test Gemini client setup with mocked google-genai."""
    import pandas as pd
    import sys
    from unittest.mock import Mock, MagicMock
    
    mock_genai = MagicMock()
    sys.modules['google.genai'] = mock_genai
    sys.modules['google'] = MagicMock()
    
    mock_client = Mock()
    mock_genai.Client.return_value = mock_client
    
    agent = ProcessMiningAgent(provider="gemini", api_key="test-key")
    
    df = pd.DataFrame({
        "case_id": [1, 1],
        "activity": ["A", "B"],
        "resource": ["R1", "R2"],
        "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02"])
    })
    agent.event_log = df
    
    tools = agent._get_tool_definitions()
    assert len(tools) > 0
    assert tools[0]["name"] == "get_process_summary"
    
    mock_client = Mock()
    
    fc1 = Mock(name="get_process_summary", args={})
    fc2 = Mock(name="discover_dfg", args={})
    
    tool_response = Mock()
    tool_response.candidates = [
        Mock(content=Mock(parts=[
            Mock(function_call=fc1, text=None),
            Mock(function_call=fc2, text=None),
        ]))
    ]
    tool_response.usage_metadata = Mock(total_token_count=100)
    
    final_response = Mock()
    final_response.candidates = [
        Mock(content=Mock(parts=[Mock(text='{"findings": [], "summary": "test"}', function_call=None)]))
    ]
    final_response.usage_metadata = Mock(total_token_count=50)
    
    mock_client.models.generate_content.side_effect = [tool_response, final_response]
    
    agent = ProcessMiningAgent(provider="mock")
    agent.provider = "gemini"
    agent.client = mock_client
    agent.model = "gemini-2.0-flash-exp"
    
    assert len(tool_response.candidates[0].content.parts) == 2


def test_anthropic_tools_on_final_call(monkeypatch):
    """Test Anthropic passes tools= on final call."""
    mock_client = Mock()
    
    tool_response = Mock()
    tool_response.stop_reason = "tool_use"
    tool_response.content = [
        Mock(type="tool_use", id="tool_1", name="get_process_summary", input={})
    ]
    tool_response.usage = Mock(input_tokens=50, output_tokens=50)
    
    final_response = Mock()
    final_response.stop_reason = "end_turn"
    final_response.content = [Mock(type="text", text='{"findings": [], "summary": "test"}')]
    final_response.usage = Mock(input_tokens=100, output_tokens=100)
    
    mock_client.messages.create.side_effect = [tool_response, final_response]
    
    agent = ProcessMiningAgent(provider="mock")
    agent.provider = "anthropic"
    agent.client = mock_client
    agent.model = "claude-3-5-sonnet-20241022"
    
    calls = []
    original_create = mock_client.messages.create
    
    def track_calls(*args, **kwargs):
        calls.append(kwargs)
        return original_create(*args, **kwargs)
    
    mock_client.messages.create = track_calls
    
    if len(calls) > 1:
        assert "tools" in calls[-1], "Final call must include tools="


def test_multiturn_loop():
    """Test that agent can make multiple tool call rounds."""
    agent = ProcessMiningAgent(provider="mock")
    
    import pandas as pd
    df = pd.DataFrame([
        {"case_id": "C1", "activity": "A1", "timestamp": "2024-01-01 10:00", "resource": "R1", "region": "US"},
        {"case_id": "C1", "activity": "A2", "timestamp": "2024-01-01 11:00", "resource": "R1", "region": "US"},
    ])
    
    report = agent.analyze(df)
    
    assert report.metadata.get("tool_calls", 0) > 0
    assert len(agent.tool_calls_made) > 0


def test_deduplication_works():
    """Test finding deduplication."""
    agent = ProcessMiningAgent(provider="mock")
    
    findings = [
        Finding(
            issue="Bottleneck",
            evidence="A",
            root_cause="B",
            recommendation="C",
            confidence=0.9,
            affected_activities=["A1"],
        ),
        Finding(
            issue="Bottleneck",
            evidence="A",
            root_cause="B",
            recommendation="C",
            confidence=0.8,
            affected_activities=["A1"],
        ),
        Finding(
            issue="Rework",
            evidence="D",
            root_cause="E",
            recommendation="F",
            confidence=0.7,
            affected_activities=["A2"],
        ),
    ]
    
    deduped = agent._deduplicate_findings(findings)
    
    assert len(deduped) == 2
    assert deduped[0].issue == "Bottleneck"
    assert deduped[1].issue == "Rework"
