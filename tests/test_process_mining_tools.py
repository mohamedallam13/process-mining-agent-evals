"""Tests for process mining tools."""

import pytest
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pm_agent_evals.process_mining_tools import ProcessMiningTools


@pytest.fixture
def sample_event_log():
    """Create a sample event log for testing."""
    base_time = datetime.now()
    events = []

    for case_id in ["CASE_1", "CASE_2"]:
        t = base_time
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


def test_process_mining_tools_initialization(sample_event_log):
    """Test tools initialize correctly."""
    tools = ProcessMiningTools(sample_event_log)
    assert len(tools.event_log) == 6


def test_get_process_summary(sample_event_log):
    """Test process summary generation."""
    tools = ProcessMiningTools(sample_event_log)
    summary = tools.get_process_summary()

    assert summary["num_cases"] == 2
    assert summary["num_events"] == 6
    assert summary["num_activities"] == 3
    assert summary["num_resources"] == 1
    assert "activities" in summary
    assert "resources" in summary
    assert "time_range" in summary


def test_discover_dfg(sample_event_log):
    """Test DFG discovery."""
    tools = ProcessMiningTools(sample_event_log)
    dfg = tools.discover_dfg()

    assert "edges" in dfg
    assert "start_activities" in dfg
    assert "end_activities" in dfg
    assert dfg["total_cases"] == 2

    assert "Start" in dfg["start_activities"]
    assert "End" in dfg["end_activities"]


def test_calculate_throughput_times(sample_event_log):
    """Test throughput time calculation."""
    tools = ProcessMiningTools(sample_event_log)
    throughput = tools.calculate_throughput_times()

    assert "activity_throughput_times" in throughput
    assert len(throughput["activity_throughput_times"]) > 0

    for activity_time in throughput["activity_throughput_times"]:
        assert "activity" in activity_time
        assert "avg_duration_minutes" in activity_time
        assert activity_time["avg_duration_minutes"] >= 0


def test_detect_rework():
    """Test rework detection."""
    base_time = datetime.now()
    events = [
        {
            "case_id": "CASE_1",
            "activity": "Process",
            "timestamp": base_time,
            "resource": "Agent_A",
            "region": "US",
        },
        {
            "case_id": "CASE_1",
            "activity": "Process",
            "timestamp": base_time + timedelta(minutes=30),
            "resource": "Agent_A",
            "region": "US",
        },
    ]

    df = pd.DataFrame(events)
    tools = ProcessMiningTools(df)
    rework = tools.detect_rework()

    assert "rework_rate" in rework
    assert rework["cases_with_rework"] == 1
    assert "Process" in rework["activity_rework_counts"]


def test_check_conformance(sample_event_log):
    """Test conformance checking."""
    tools = ProcessMiningTools(sample_event_log)
    reference_model = ["Start", "Process", "End"]

    conformance = tools.check_conformance(reference_model)

    assert "conformance_rate" in conformance
    assert conformance["conformance_rate"] >= 0.0
    assert conformance["conformance_rate"] <= 1.0
    assert conformance["total_cases"] == 2


def test_analyze_resource_performance(sample_event_log):
    """Test resource performance analysis."""
    tools = ProcessMiningTools(sample_event_log)
    performance = tools.analyze_resource_performance()

    assert "resource_performance" in performance
    assert len(performance["resource_performance"]) >= 1


def test_compare_attribute_groups(sample_event_log):
    """Test attribute group comparison."""
    tools = ProcessMiningTools(sample_event_log)
    comparison = tools.compare_attribute_groups("region")

    assert "attribute" in comparison
    assert comparison["attribute"] == "region"
    assert "groups" in comparison


def test_compare_nonexistent_attribute(sample_event_log):
    """Test comparison with non-existent attribute."""
    tools = ProcessMiningTools(sample_event_log)
    result = tools.compare_attribute_groups("nonexistent")

    assert "error" in result
