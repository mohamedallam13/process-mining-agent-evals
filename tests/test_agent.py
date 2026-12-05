"""Tests for process mining agent."""

import pytest
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pm_agent_evals.agent import ProcessMiningAgent, Finding, AnalysisReport


@pytest.fixture
def sample_event_log():
    """Create a sample event log for testing."""
    base_time = datetime.now()
    events = []

    for case_idx in range(10):
        case_id = f"CASE_{case_idx}"
        t = base_time + timedelta(days=case_idx)

        for activity in [
            "Order Received",
            "Credit Check",
            "Order Approval",
            "Goods Shipment",
            "Payment Received",
        ]:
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
            duration = 30 if activity != "Order Approval" else 300
            t += timedelta(minutes=duration)

    return pd.DataFrame(events)


def test_agent_initialization():
    """Test agent initializes in mock mode."""
    agent = ProcessMiningAgent(provider="mock")
    assert agent.provider == "mock"


def test_finding_model():
    """Test Finding data model."""
    finding = Finding(
        issue="Test Issue",
        evidence="Test evidence",
        root_cause="Test cause",
        recommendation="Test recommendation",
        confidence=0.85,
        affected_activities=["Activity1"],
    )

    assert finding.issue == "Test Issue"
    assert finding.confidence == 0.85
    assert len(finding.affected_activities) == 1


def test_finding_confidence_validation():
    """Test that confidence is validated."""
    with pytest.raises(Exception):
        Finding(
            issue="Test",
            evidence="Evidence",
            root_cause="Cause",
            recommendation="Rec",
            confidence=1.5,
        )


def test_mock_analysis(sample_event_log):
    """Test agent produces analysis in mock mode."""
    agent = ProcessMiningAgent(provider="mock")
    report = agent.analyze(sample_event_log)

    assert isinstance(report, AnalysisReport)
    assert isinstance(report.findings, list)
    assert len(report.summary) > 0
    assert report.metadata["provider"] == "mock"


def test_mock_analysis_identifies_bottleneck(sample_event_log):
    """Test that mock agent identifies bottleneck."""
    agent = ProcessMiningAgent(provider="mock")
    report = agent.analyze(sample_event_log)

    bottleneck_found = any("Bottleneck" in f.issue for f in report.findings)
    assert bottleneck_found, "Should identify bottleneck at Order Approval"


def test_analysis_report_structure(sample_event_log):
    """Test that analysis report has correct structure."""
    agent = ProcessMiningAgent(provider="mock")
    report = agent.analyze(sample_event_log)

    for finding in report.findings:
        assert hasattr(finding, "issue")
        assert hasattr(finding, "evidence")
        assert hasattr(finding, "root_cause")
        assert hasattr(finding, "recommendation")
        assert hasattr(finding, "confidence")
        assert 0.0 <= finding.confidence <= 1.0


def test_analysis_no_hallucinated_activities(sample_event_log):
    """Test that agent doesn't hallucinate activities."""
    agent = ProcessMiningAgent(provider="mock")
    report = agent.analyze(sample_event_log)

    actual_activities = set(sample_event_log["activity"].unique())

    for finding in report.findings:
        for activity in finding.affected_activities:
            assert (
                activity in actual_activities
            ), f"Activity '{activity}' not in actual event log"


def test_analysis_no_hallucinated_resources(sample_event_log):
    """Test that agent doesn't hallucinate resources."""
    agent = ProcessMiningAgent(provider="mock")
    report = agent.analyze(sample_event_log)

    actual_resources = set(sample_event_log["resource"].unique())

    for finding in report.findings:
        for resource in finding.affected_resources:
            assert resource in actual_resources, f"Resource '{resource}' not in actual event log"
