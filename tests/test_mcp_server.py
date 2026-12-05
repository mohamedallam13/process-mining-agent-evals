"""Tests for the MCP server: tool list, path containment, and tool execution."""

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pm_agent_evals.mcp_server as server


def _write_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "case_id": [1, 1, 2],
            "activity": ["A", "B", "A"],
            "resource": ["R1", "R2", "R1"],
            "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        }
    ).to_csv(path, index=False)


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    monkeypatch.setattr(server, "current_log", None)


def test_tool_definitions():
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {
        "load_event_log",
        "get_process_summary",
        "discover_dfg",
        "calculate_throughput_times",
        "detect_rework",
        "check_conformance",
        "analyze_resource_performance",
        "compare_attribute_groups",
    }
    load_tool = next(t for t in tools if t.name == "load_event_log")
    assert "file_path" in load_tool.inputSchema["properties"]


def test_load_event_log_path_containment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    inside = tmp_path / "evals" / "scenarios" / "ok.csv"
    outside = tmp_path / "outside.csv"
    _write_log(inside)
    _write_log(outside)

    ok = json.loads(asyncio.run(server.call_tool("load_event_log", {"file_path": str(inside)}))[0].text)
    assert ok["status"] == "loaded" and ok["num_cases"] == 2

    for bad in (str(outside), "evals/scenarios/../../outside.csv", "../../etc/passwd"):
        res = json.loads(asyncio.run(server.call_tool("load_event_log", {"file_path": bad}))[0].text)
        assert "within evals/scenarios" in res["error"], bad


def test_tools_require_loaded_log():
    res = json.loads(asyncio.run(server.call_tool("get_process_summary", {}))[0].text)
    assert "No event log loaded" in res["error"]


def test_process_summary_after_load(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "evals" / "scenarios" / "ok.csv"
    _write_log(path)

    async def run():
        await server.call_tool("load_event_log", {"file_path": str(path)})
        return json.loads((await server.call_tool("get_process_summary", {}))[0].text)

    content = asyncio.run(run())
    assert content["num_cases"] == 2
    assert content["num_events"] == 3
    assert content["num_activities"] == 2
    assert content["num_resources"] == 2
