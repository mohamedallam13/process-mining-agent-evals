"""Tests for data generator."""

import pytest
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pm_agent_evals.data_generator import EventLogGenerator, IssueType


def test_generator_initialization():
    """Test generator initializes correctly."""
    gen = EventLogGenerator(seed=42)
    assert gen.case_counter == 1000


def test_generate_normal_scenario():
    """Test generating a scenario without issues."""
    gen = EventLogGenerator(seed=42)
    event_log, ground_truth = gen.generate_scenario("test", num_cases=5, issues=[])

    assert isinstance(event_log, pd.DataFrame)
    assert len(event_log) > 0
    assert "case_id" in event_log.columns
    assert "activity" in event_log.columns
    assert "timestamp" in event_log.columns
    assert "resource" in event_log.columns

    assert ground_truth["scenario_name"] == "test"
    assert ground_truth["num_cases"] == 5


def test_generate_bottleneck_scenario():
    """Test generating a scenario with bottleneck issue."""
    gen = EventLogGenerator(seed=42)
    issues = [
        {
            "type": IssueType.BOTTLENECK,
            "activity": "Order Approval",
            "bottleneck_probability": 1.0,
            "description": "Test bottleneck",
        }
    ]

    event_log, ground_truth = gen.generate_scenario("bottleneck_test", num_cases=10, issues=issues)

    assert len(ground_truth["expected_findings"]) == 1
    assert ground_truth["expected_findings"][0]["issue_type"] == IssueType.BOTTLENECK

    approval_events = event_log[event_log["activity"] == "Order Approval"]
    assert len(approval_events) > 0


def test_generate_compliance_skip_scenario():
    """Test generating a scenario with compliance violations."""
    gen = EventLogGenerator(seed=42)
    issues = [
        {
            "type": IssueType.COMPLIANCE_SKIP,
            "activity": "Credit Check",
            "skip_probability": 1.0,
            "description": "Test skip",
        }
    ]

    event_log, ground_truth = gen.generate_scenario("compliance_test", num_cases=20, issues=issues)

    unique_activities = event_log["activity"].unique()

    missing_credit_check_cases = 0
    for case_id in event_log["case_id"].unique():
        case_events = event_log[event_log["case_id"] == case_id]
        if "Credit Check" not in case_events["activity"].values:
            missing_credit_check_cases += 1

    assert missing_credit_check_cases > 0


def test_event_log_sorted_by_time():
    """Test that generated event logs are sorted by timestamp."""
    gen = EventLogGenerator(seed=42)
    event_log, _ = gen.generate_scenario("time_test", num_cases=5, issues=[])

    event_log["timestamp"] = pd.to_datetime(event_log["timestamp"])
    assert event_log["timestamp"].is_monotonic_increasing


def test_case_ids_unique_across_scenarios():
    """Test that case IDs don't overlap across multiple scenarios."""
    gen = EventLogGenerator(seed=42)

    log1, _ = gen.generate_scenario("scenario1", num_cases=10, issues=[])
    log2, _ = gen.generate_scenario("scenario2", num_cases=10, issues=[])

    case_ids_1 = set(log1["case_id"].unique())
    case_ids_2 = set(log2["case_id"].unique())

    assert len(case_ids_1 & case_ids_2) == 0
