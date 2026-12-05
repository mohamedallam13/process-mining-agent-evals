"""Tests for handling unsorted event logs."""

import pytest
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pm_agent_evals.process_mining_tools import ProcessMiningTools


def test_unsorted_log_handling():
    """Test that tools handle unsorted logs correctly."""
    base_time = datetime.now()
    
    events = [
        {
            "case_id": "CASE_2",
            "activity": "End",
            "timestamp": base_time + timedelta(hours=2),
            "resource": "Agent_A",
            "region": "US",
        },
        {
            "case_id": "CASE_1",
            "activity": "Start",
            "timestamp": base_time,
            "resource": "Agent_A",
            "region": "US",
        },
        {
            "case_id": "CASE_2",
            "activity": "Start",
            "timestamp": base_time + timedelta(hours=1),
            "resource": "Agent_A",
            "region": "US",
        },
        {
            "case_id": "CASE_1",
            "activity": "End",
            "timestamp": base_time + timedelta(hours=3),
            "resource": "Agent_A",
            "region": "US",
        },
    ]
    
    df = pd.DataFrame(events)
    
    tools = ProcessMiningTools(df)
    
    for case_id in tools.event_log["case_id"].unique():
        case_events = tools.event_log[tools.event_log["case_id"] == case_id]
        assert case_events["timestamp"].is_monotonic_increasing, f"Case {case_id} not sorted"


def test_throughput_on_unsorted_log():
    """Test throughput calculation doesn't crash on unsorted logs."""
    base_time = datetime.now()
    
    events = [
        {
            "case_id": "CASE_2",
            "activity": "Process",
            "timestamp": base_time + timedelta(hours=2),
            "resource": "Agent_A",
            "region": "US",
        },
        {
            "case_id": "CASE_1",
            "activity": "Start",
            "timestamp": base_time,
            "resource": "Agent_A",
            "region": "US",
        },
        {
            "case_id": "CASE_2",
            "activity": "Start",
            "timestamp": base_time + timedelta(hours=1),
            "resource": "Agent_A",
            "region": "US",
        },
        {
            "case_id": "CASE_1",
            "activity": "Process",
            "timestamp": base_time + timedelta(hours=1),
            "resource": "Agent_A",
            "region": "US",
        },
    ]
    
    df = pd.DataFrame(events)
    
    tools = ProcessMiningTools(df)
    
    result = tools.calculate_throughput_times()
    
    assert "activity_throughput_times" in result
    assert isinstance(result["activity_throughput_times"], list)


def test_index_reset_after_sort():
    """Test that index is reset after sorting."""
    base_time = datetime.now()
    
    events = [
        {"case_id": "CASE_1", "activity": "B", "timestamp": base_time + timedelta(hours=1), "resource": "A", "region": "US"},
        {"case_id": "CASE_1", "activity": "A", "timestamp": base_time, "resource": "A", "region": "US"},
    ]
    
    df = pd.DataFrame(events)
    
    tools = ProcessMiningTools(df)
    
    assert tools.event_log.index[0] == 0
    assert tools.event_log.index[1] == 1
