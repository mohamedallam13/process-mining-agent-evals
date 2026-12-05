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


def _event_log():
    import pandas as pd

    return pd.DataFrame(
        [
            {"case_id": "C1", "activity": "A", "timestamp": "2024-01-01 10:00", "resource": "R1", "region": "US"},
            {"case_id": "C1", "activity": "B", "timestamp": "2024-01-01 12:00", "resource": "R2", "region": "US"},
            {"case_id": "C2", "activity": "A", "timestamp": "2024-01-02 10:00", "resource": "R1", "region": "EU"},
            {"case_id": "C2", "activity": "B", "timestamp": "2024-01-02 15:00", "resource": "R2", "region": "EU"},
        ]
    )


FINAL_JSON = json.dumps(
    {
        "findings": [
            {
                "issue": "Bottleneck at B",
                "evidence": "avg_duration_minutes: 240",
                "root_cause": "capacity",
                "recommendation": "add staff",
                "confidence": 0.9,
                "affected_activities": ["B"],
                "affected_resources": [],
            }
        ],
        "summary": "B is slow",
    }
)


def test_openai_loop_runs_parallel_tool_calls_and_parses_report():
    """Real agent loop with a scripted OpenAI client: two parallel tool calls, then a JSON report."""
    from types import SimpleNamespace as NS

    def tool_call(call_id, name):
        return NS(id=call_id, function=NS(name=name, arguments="{}"))

    first = NS(
        choices=[NS(message=NS(tool_calls=[tool_call("c1", "get_process_summary"), tool_call("c2", "discover_dfg")], content=None))],
        usage=NS(total_tokens=100),
    )
    stop = NS(choices=[NS(message=NS(tool_calls=None, content="done"))], usage=NS(total_tokens=10))
    final = NS(choices=[NS(message=NS(tool_calls=None, content=FINAL_JSON))], usage=NS(total_tokens=50))

    client = Mock()
    client.chat.completions.create.side_effect = [first, stop, final]

    agent = ProcessMiningAgent(provider="mock")
    agent.provider, agent.client, agent.model = "openai", client, "test-model"

    report = agent.analyze(_event_log())

    assert [c["tool"] for c in agent.tool_calls_made] == ["get_process_summary", "discover_dfg"]
    assert report.findings[0].issue == "Bottleneck at B"
    assert report.metadata["provider"] == "openai"
    assert report.metadata["total_tokens"] == 160
    # both tool results were sent back to the model in the next request
    sent = client.chat.completions.create.call_args_list[1].kwargs["messages"]
    assert [m["tool_call_id"] for m in sent if isinstance(m, dict) and m.get("role") == "tool"] == ["c1", "c2"]


def test_gemini_loop_batches_function_responses():
    """Real agent loop with a scripted Gemini client; parallel calls must come back in ONE user message."""
    from types import SimpleNamespace as NS
    from google.genai import types

    def fc_part(name):
        return types.Part(function_call=types.FunctionCall(name=name, args={}))

    tool_turn = NS(
        candidates=[NS(content=NS(parts=[fc_part("get_process_summary"), fc_part("discover_dfg")]))],
        usage_metadata=NS(total_token_count=100),
    )
    text_turn = NS(
        candidates=[NS(content=NS(parts=[types.Part(text="done")]))], usage_metadata=NS(total_token_count=10)
    )
    final_turn = NS(
        candidates=[NS(content=NS(parts=[types.Part(text=FINAL_JSON)]))], usage_metadata=NS(total_token_count=50)
    )

    seen_contents = []
    script = iter([tool_turn, text_turn, final_turn])

    def fake_generate_content(*, model, contents, config):
        seen_contents.append([(c.role, len(c.parts), [bool(p.function_response) for p in c.parts]) for c in contents])
        return next(script)

    client = NS(models=NS(generate_content=fake_generate_content))
    agent = ProcessMiningAgent(provider="mock")
    agent.provider, agent.client, agent.model = "gemini", client, "test-model"

    report = agent.analyze(_event_log())

    assert [c["tool"] for c in agent.tool_calls_made] == ["get_process_summary", "discover_dfg"]
    assert report.findings[0].affected_activities == ["B"]
    assert report.metadata["total_tokens"] == 160
    # second request: user, model(2 function calls), user(2 function responses in ONE message)
    second = seen_contents[1]
    assert second[-1] == ("user", 2, [True, True])


def test_anthropic_loop_sends_tool_results_and_keeps_tools_on_final_call():
    """Real agent loop with a scripted Anthropic client."""
    from types import SimpleNamespace as NS

    tool_turn = NS(
        stop_reason="tool_use",
        content=[NS(type="tool_use", id="t1", name="get_process_summary", input={})],
        usage=NS(input_tokens=50, output_tokens=50),
    )
    stop_turn = NS(stop_reason="end_turn", content=[NS(type="text", text="done")], usage=NS(input_tokens=10, output_tokens=10))
    final_turn = NS(stop_reason="end_turn", content=[NS(type="text", text=FINAL_JSON)], usage=NS(input_tokens=20, output_tokens=20))

    script = iter([tool_turn, stop_turn, final_turn])
    snapshots = []

    def fake_create(**kwargs):
        snapshots.append({"tools": "tools" in kwargs, "last": kwargs["messages"][-1]})
        return next(script)

    client = Mock()
    client.messages.create.side_effect = fake_create

    agent = ProcessMiningAgent(provider="mock")
    agent.provider, agent.client, agent.model = "anthropic", client, "test-model"

    report = agent.analyze(_event_log())

    assert [c["tool"] for c in agent.tool_calls_made] == ["get_process_summary"]
    assert report.findings[0].issue == "Bottleneck at B"
    assert report.metadata["total_tokens"] == 100 + 20 + 40
    assert len(snapshots) == 3
    assert all(s["tools"] for s in snapshots)  # tools= is passed on every call, including the last
    assert snapshots[1]["last"]["content"][0]["tool_use_id"] == "t1"  # tool result sent back after the tool call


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
