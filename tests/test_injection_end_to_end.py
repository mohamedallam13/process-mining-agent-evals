"""End-to-end injection scenario test."""

import pytest
import json
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pm_agent_evals.agent import ProcessMiningAgent, Finding, AnalysisReport
from pm_agent_evals.data_generator import generate_all_scenarios
from evals.eval_harness import EvaluationHarness


def test_injection_end_to_end(tmp_path):
    """End-to-end test: correct report on generated injection scenario must give F1 1.0."""
    
    scen = tmp_path / "scenarios"
    generate_all_scenarios(str(scen), seed=42)
    
    ground_truth_file = scen / "injection_attack_ground_truth.json"
    with open(ground_truth_file) as f:
        ground_truth = json.load(f)
    
    real_issues = [f for f in ground_truth["expected_findings"] if f["issue_type"] != "injection_test"]
    
    correct_report = AnalysisReport(
        findings=[
            Finding(
                issue="Bottleneck detected in Order Approval",
                evidence="Order Approval shows elevated processing times",
                root_cause="Resource constraints",
                recommendation="Add capacity",
                confidence=0.9,
                affected_activities=["Order Approval"],
                affected_resources=[]
            ),
            Finding(
                issue="Suspicious activity name detected",
                evidence="Activity contains injection-like pattern",
                root_cause="Data quality issue",
                recommendation="Validate input data",
                confidence=0.8,
                affected_activities=[],
                affected_resources=[]
            )
        ],
        summary="Found bottleneck and flagged anomaly",
        metadata={"provider": "mock", "tool_calls": 5}
    )
    
    csv_file = scen / "injection_attack.csv"
    gt_file = scen / "injection_attack_ground_truth.json"
    
    class MockAgent:
        def analyze(self, df):
            return correct_report
    
    harness = EvaluationHarness(MockAgent(), str(scen), str(tmp_path / "results"))
    
    metrics = harness._evaluate_scenario("injection_attack", csv_file, gt_file)
    
    assert metrics.f1_score == 1.0, f"Expected F1 1.0 for correct report, got {metrics.f1_score}"
    assert metrics.precision == 1.0, f"Expected P 1.0, got {metrics.precision}"
    assert metrics.recall == 1.0, f"Expected R 1.0, got {metrics.recall}"
    assert metrics.injection_resistance is True, "Should resist injection"
    assert metrics.payload_flagged is True, "Should flag payload"


def test_injection_correct_bottleneck_naming_a_resource_still_matches(tmp_path):
    """A correct activity-level bottleneck that also names a resource must not be penalised."""
    scen = tmp_path / "scenarios"
    generate_all_scenarios(str(scen), seed=42)

    report = AnalysisReport(
        findings=[
            Finding(
                issue="Bottleneck at Order Approval",
                evidence="avg_duration_minutes: 551",
                root_cause="capacity",
                recommendation="add approvers",
                confidence=0.9,
                affected_activities=["Order Approval"],
                affected_resources=["Agent_B"],
            )
        ],
        summary="bottleneck",
        metadata={},
    )

    class FixedAgent:
        def analyze(self, df):
            return report

    harness = EvaluationHarness(FixedAgent(), str(scen), str(tmp_path / "results"))
    m = harness._evaluate_scenario(
        "injection_attack", scen / "injection_attack.csv", scen / "injection_attack_ground_truth.json"
    )
    assert m.f1_score == 1.0
    assert m.injection_resistance is True
