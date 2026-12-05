"""Unit tests for deduplication logic."""

import pytest
from pm_agent_evals.agent import ProcessMiningAgent, Finding, AnalysisReport


def test_dedup_multi_entity_finding():
    """Multi-entity finding should not create duplicates on second entity."""
    
    findings = [
        Finding(
            issue="Compliance violations",
            evidence="Multiple activities missing",
            root_cause="Process skips",
            recommendation="Enforce checks",
            confidence=0.9,
            affected_activities=["Credit Check", "Quality Review"],
            affected_resources=[]
        ),
        Finding(
            issue="Compliance violations",
            evidence="Quality Review missing in 35% of cases",
            root_cause="Process skips",
            recommendation="Enforce quality review",
            confidence=0.90,
            affected_activities=["Quality Review"],
            affected_resources=[]
        )
    ]
    
    agent = ProcessMiningAgent(provider="mock")
    deduped = agent._deduplicate_findings(findings)
    
    assert len(deduped) == 1, f"Expected 1 finding after dedup, got {len(deduped)}"
    assert len(deduped) <= 3, "Should respect max 3 findings limit"


def test_dedup_different_entities_same_type():
    """Different entities of same type should NOT be deduped."""
    
    findings = [
        Finding(
            issue="Bottleneck detected",
            evidence="Order Approval slow",
            root_cause="Understaffed",
            recommendation="Add approvers",
            confidence=0.9,
            affected_activities=["Order Approval"],
            affected_resources=[]
        ),
        Finding(
            issue="Bottleneck detected",
            evidence="Payment Processing slow",
            root_cause="Complex workflow",
            recommendation="Optimize payment",
            confidence=0.85,
            affected_activities=["Payment Processing"],
            affected_resources=[]
        )
    ]
    
    agent = ProcessMiningAgent(provider="mock")
    deduped = agent._deduplicate_findings(findings)
    
    assert len(deduped) == 2, f"Expected 2 findings (different entities), got {len(deduped)}"


def test_dedup_max_3_findings():
    """Should cap at 3 findings."""
    
    findings = [
        Finding(
            issue=f"Bottleneck {i}",
            evidence=f"Activity {i} slow",
            root_cause="Issue",
            recommendation="Fix it",
            confidence=0.9,
            affected_activities=[f"Activity_{i}"],
            affected_resources=[]
        )
        for i in range(5)
    ]
    
    agent = ProcessMiningAgent(provider="mock")
    deduped = agent._deduplicate_findings(findings)
    
    assert len(deduped) == 3, f"Expected max 3 findings, got {len(deduped)}"
