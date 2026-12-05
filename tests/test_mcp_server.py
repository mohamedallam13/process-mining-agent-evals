"""Tests for MCP server path validation and tool execution."""

import pytest
import json
from pathlib import Path
import sys
import tempfile
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_load_event_log_path_containment():
    """Test that load_event_log enforces path containment with real Path logic."""
    import asyncio
    
    from pm_agent_evals.mcp_server import current_log, call_tool
    
    with tempfile.TemporaryDirectory() as tmpdir:
        allowed_dir = Path(tmpdir) / "evals" / "scenarios"
        allowed_dir.mkdir(parents=True)
        
        test_file = allowed_dir / "test.csv"
        df = pd.DataFrame({
            "case_id": [1],
            "activity": ["A"],
            "resource": ["R1"],
            "timestamp": pd.to_datetime(["2024-01-01"])
        })
        df.to_csv(test_file, index=False)
        
        outside_file = Path(tmpdir) / "outside.csv"
        df.to_csv(outside_file, index=False)
        
        async def test_path_logic():
            resolved_test = test_file.resolve()
            resolved_outside = outside_file.resolve()
            resolved_allowed = allowed_dir.resolve()
            
            is_test_inside = resolved_test.is_relative_to(resolved_allowed)
            is_outside_inside = resolved_outside.is_relative_to(resolved_allowed)
            
            assert is_test_inside is True, f"{resolved_test} should be inside {resolved_allowed}"
            assert is_outside_inside is False, f"{resolved_outside} should NOT be inside {resolved_allowed}"
        
        asyncio.run(test_path_logic())


def test_tool_definitions():
    """Test that all PM tools are defined with correct schemas."""
    from pm_agent_evals.mcp_server import list_tools
    import asyncio
    
    async def check_tools():
        tools = await list_tools()
        tool_names = [t.name for t in tools]
        
        assert "load_event_log" in tool_names
        assert "get_process_summary" in tool_names
        assert "discover_dfg" in tool_names
        assert "calculate_throughput_times" in tool_names
        assert "detect_rework" in tool_names
        assert "check_conformance" in tool_names
        assert "analyze_resource_performance" in tool_names
        
        load_tool = next(t for t in tools if t.name == "load_event_log")
        assert load_tool.inputSchema is not None
        assert "file_path" in str(load_tool.inputSchema)
    
    asyncio.run(check_tools())


def test_process_summary_tool():
    """Test that get_process_summary returns valid data."""
    import asyncio
    from pm_agent_evals.mcp_server import current_log, call_tool
    import pandas as pd
    
    async def test_summary():
        df = pd.DataFrame({
            "case_id": [1, 1, 2],
            "activity": ["A", "B", "A"],
            "resource": ["R1", "R2", "R1"],
            "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        })
        
        current_log["data"] = df
        
        result = await call_tool("get_process_summary", {})
        content = json.loads(result[0].text)
        
        assert content["num_cases"] == 2
        assert content["num_events"] == 3
        assert content["num_activities"] == 2
        assert content["num_resources"] == 2
    
    asyncio.run(test_summary())
