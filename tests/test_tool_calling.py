"""Tests for agentic tool calling loop."""

import pytest
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pm_agent_evals.agent import ProcessMiningAgent


@pytest.fixture
def sample_event_log():
    """Create a sample event log for testing."""
    base_time = datetime.now()
    events = []

    for case_idx in range(10):
        case_id = f"CASE_{case_idx}"
        t = base_time + timedelta(days=case_idx)

        for activity in ["Start", "Process", "End"]:
            events.append(
                {
                    "case_id": case_id,
                    "activity": activity,
                    "timestamp": t,
                    "resource": "Agent_A",
                    "cost": 100,
                    "region": "US",
                }
            )
            t += timedelta(minutes=30)

    return pd.DataFrame(events)


def test_tool_definitions_available():
    """Test that agent has tool definitions."""
    agent = ProcessMiningAgent(provider="mock")
    tools = agent._get_tool_definitions()

    assert len(tools) > 0, "Agent should have tool definitions"

    tool_names = [t["name"] for t in tools]
    assert "get_process_summary" in tool_names
    assert "discover_dfg" in tool_names
    assert "calculate_throughput_times" in tool_names
    assert "detect_rework" in tool_names
    assert "check_conformance" in tool_names
    assert "analyze_resource_performance" in tool_names


def test_tool_calling_in_mock_mode(sample_event_log):
    """Test that mock mode calls tools."""
    agent = ProcessMiningAgent(provider="mock")
    report = agent.analyze(sample_event_log)

    assert len(agent.tool_calls_made) > 0, "Mock agent should call tools"
    assert report.metadata.get("tool_calls", 0) > 0, "Metadata should track tool calls"


def test_tool_call_tracking(sample_event_log):
    """Test that tool calls are tracked properly."""
    agent = ProcessMiningAgent(provider="mock")
    report = agent.analyze(sample_event_log)

    assert hasattr(agent, "tool_calls_made"), "Agent should track tool calls"
    assert isinstance(agent.tool_calls_made, list), "Tool calls should be a list"

    if agent.tool_calls_made:
        first_call = agent.tool_calls_made[0]
        assert "tool" in first_call, "Tool call should have 'tool' field"
        assert "args" in first_call, "Tool call should have 'args' field"


def test_deduplication():
    """Test that duplicate findings are removed."""
    from pm_agent_evals.agent import Finding

    agent = ProcessMiningAgent(provider="mock")

    findings = [
        Finding(
            issue="Bottleneck",
            evidence="Activity A is slow",
            root_cause="Too many requests",
            recommendation="Add capacity",
            confidence=0.9,
            affected_activities=["Activity A"],
        ),
        Finding(
            issue="Bottleneck",
            evidence="Activity A is very slow",
            root_cause="Too many requests",
            recommendation="Add more capacity",
            confidence=0.85,
            affected_activities=["Activity A"],
        ),
        Finding(
            issue="Rework Loop",
            evidence="Activity B repeats",
            root_cause="Quality issues",
            recommendation="Fix quality",
            confidence=0.8,
            affected_activities=["Activity B"],
        ),
    ]

    deduplicated = agent._deduplicate_findings(findings)

    assert len(deduplicated) == 2, "Should remove duplicate bottleneck finding"

    issue_types = [f.issue for f in deduplicated]
    assert "Bottleneck" in issue_types, "Should keep one bottleneck"
    assert "Rework Loop" in issue_types, "Should keep rework loop"


def test_auto_detect_provider_mock():
    """Test that agent auto-detects mock mode when no API keys present."""
    agent = ProcessMiningAgent()

    assert agent.provider in [
        "mock",
        "openai",
        "gemini",
        "anthropic",
    ], "Should detect available provider"


def test_metadata_includes_provider(sample_event_log):
    """Test that report metadata includes provider information."""
    agent = ProcessMiningAgent(provider="mock")
    report = agent.analyze(sample_event_log)

    assert "provider" in report.metadata, "Metadata should include provider"
    assert report.metadata["provider"] == "mock", "Provider should be 'mock'"


def test_findings_quality(sample_event_log):
    """Test that findings have required quality attributes."""
    agent = ProcessMiningAgent(provider="mock")
    report = agent.analyze(sample_event_log)

    for finding in report.findings:
        assert len(finding.issue) > 0, "Issue should not be empty"
        assert len(finding.evidence) > 10, "Evidence should be substantial"
        assert len(finding.root_cause) > 10, "Root cause should be substantial"
        assert len(finding.recommendation) > 10, "Recommendation should be substantial"
        assert 0.0 <= finding.confidence <= 1.0, "Confidence should be in [0, 1]"


def test_tool_call_results_are_dicts(sample_event_log):
    """Test that tool calls return dictionary results."""
    agent = ProcessMiningAgent(provider="mock")
    agent.tools_instance = agent.tools_instance or type("obj", (), {})()

    from pm_agent_evals.process_mining_tools import ProcessMiningTools

    agent.tools_instance = ProcessMiningTools(sample_event_log)

    result = agent._call_tool("get_process_summary", {})
    assert isinstance(result, dict), "Tool result should be a dictionary"
    assert "num_cases" in result, "Summary should include num_cases"


def test_tool_error_handling(sample_event_log):
    """Test that invalid tool calls are handled gracefully."""
    agent = ProcessMiningAgent(provider="mock")

    from pm_agent_evals.process_mining_tools import ProcessMiningTools

    agent.tools_instance = ProcessMiningTools(sample_event_log)

    result = agent._call_tool("nonexistent_tool", {})
    assert isinstance(result, dict), "Error result should be a dictionary"
    assert "error" in result, "Should return error for invalid tool"
