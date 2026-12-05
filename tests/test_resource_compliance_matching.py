"""Unit tests for resource/compliance matching logic."""

import pytest
from pm_agent_evals.agent import AnalysisReport, Finding
from evals.eval_harness import EvaluationHarness


def test_resource_unrelated_bottlenecks_dont_match():
    """Two unrelated plain bottleneck findings must NOT satisfy resource_issue."""
    
    report = AnalysisReport(
        findings=[
            Finding(
                issue="Bottleneck detected",
                evidence="Agent_D slow",
                root_cause="Resource issue",
                recommendation="Address resource",
                confidence=0.9,
                affected_activities=[],
                affected_resources=["Agent_D"]
            ),
            Finding(
                issue="Bottleneck detected",
                evidence="Payment Received slow",
                root_cause="Process issue",
                recommendation="Optimize",
                confidence=0.85,
                affected_activities=["Payment Received"],
                affected_resources=[]
            )
        ],
        summary="Two bottlenecks",
        metadata={}
    )
    
    ground_truth = {
        "expected_findings": [
            {
                "issue_type": "resource_issue",
                "affected_activity": "Payment Received",
                "affected_resource": "Agent_D"
            }
        ]
    }
    
    harness = EvaluationHarness(None, "", "")
    p, r, f1 = harness._compute_precision_recall(report, ground_truth, "resource_delays")
    
    assert f1 == 0.0, f"Expected F1 0.0 for unrelated bottlenecks, got {f1} (P={p}, R={r})"


def test_resource_combined_in_one_finding():
    """Model reports both in one finding -> should also match."""
    
    report = AnalysisReport(
        findings=[
            Finding(
                issue="Resource performance issue",
                evidence="Agent_D slow on Payment Received (avg 180 min)",
                root_cause="Agent_D performance",
                recommendation="Address Agent_D",
                confidence=0.9,
                affected_activities=["Payment Received"],
                affected_resources=["Agent_D"]
            )
        ],
        summary="Resource issue",
        metadata={}
    )
    
    ground_truth = {
        "expected_findings": [
            {
                "issue_type": "resource_issue",
                "affected_activity": "Payment Received",
                "affected_resource": "Agent_D"
            }
        ]
    }
    
    harness = EvaluationHarness(None, "", "")
    p, r, f1 = harness._compute_precision_recall(report, ground_truth, "resource_delays")
    
    assert f1 == 1.0, f"Expected F1 1.0 for combined finding, got {f1}"


def test_bottleneck_with_resource_matches_resource_issue():
    """Correct bottleneck finding that also names a resource must match resource_issue."""
    
    report = AnalysisReport(
        findings=[
            Finding(
                issue="Bottleneck in Payment Received by Agent_D",
                evidence="Agent_D on Payment Received: avg 180 min",
                root_cause="Resource performance",
                recommendation="Address Agent_D",
                confidence=0.9,
                affected_activities=["Payment Received"],
                affected_resources=["Agent_D"]
            )
        ],
        summary="Resource bottleneck",
        metadata={}
    )
    
    ground_truth = {
        "expected_findings": [
            {
                "issue_type": "resource_issue",
                "affected_activity": "Payment Received",
                "affected_resource": "Agent_D"
            }
        ]
    }
    
    harness = EvaluationHarness(None, "", "")
    p, r, f1 = harness._compute_precision_recall(report, ground_truth, "resource_delays")
    
    assert f1 == 1.0, f"Expected F1 1.0 for bottleneck naming resource, got {f1}"
    
    
def test_bottleneck_still_matches_bottleneck():
    """A bottleneck finding with a resource should still match a bottleneck expectation."""
    
    report = AnalysisReport(
        findings=[
            Finding(
                issue="Bottleneck detected",
                evidence="Order Approval slow (processed by Agent_C)",
                root_cause="Understaffed",
                recommendation="Add approvers",
                confidence=0.9,
                affected_activities=["Order Approval"],
                affected_resources=["Agent_C"]
            )
        ],
        summary="Bottleneck found",
        metadata={}
    )
    
    ground_truth = {
        "expected_findings": [
            {"issue_type": "bottleneck", "affected_activity": "Order Approval", "affected_resource": None}
        ]
    }
    
    harness = EvaluationHarness(None, "", "")
    p, r, f1 = harness._compute_precision_recall(report, ground_truth, "bottleneck_approval")
    
    assert f1 == 1.0, f"Expected F1 1.0 for bottleneck with resource, got {f1}"


def test_split_activity_and_resource_findings_score_zero():
    """Documented strictness: slow activity and slow agent reported as two findings scores 0."""
    report = AnalysisReport(
        findings=[
            Finding(
                issue="Bottleneck at Payment Received",
                evidence="avg_duration_minutes: 543",
                root_cause="slow step",
                recommendation="investigate",
                confidence=0.9,
                affected_activities=["Payment Received"],
                affected_resources=[],
            ),
            Finding(
                issue="Resource Performance: Agent_D",
                evidence="avg_duration_minutes: 900",
                root_cause="slow agent",
                recommendation="rebalance",
                confidence=0.9,
                affected_activities=[],
                affected_resources=["Agent_D"],
            ),
        ],
        summary="split",
        metadata={},
    )
    ground_truth = {
        "expected_findings": [
            {"issue_type": "resource_issue", "affected_activity": "Payment Received", "affected_resource": "Agent_D"}
        ]
    }
    harness = EvaluationHarness(None, "", "")
    _, recall, f1 = harness._compute_precision_recall(report, ground_truth, "resource_delays")
    assert recall == 0.0 and f1 == 0.0
