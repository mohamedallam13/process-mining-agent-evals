"""MCP server exposing process mining tools."""

import asyncio
import json
from typing import Any
import pandas as pd
from mcp.server import Server
from mcp.types import Tool, TextContent
import mcp.server.stdio

from .process_mining_tools import ProcessMiningTools


app = Server("process-mining-tools")

current_log: ProcessMiningTools | None = None


@app.list_tools()
async def list_tools() -> list[Tool]:
    """List available process mining tools."""
    return [
        Tool(
            name="load_event_log",
            description="Load an event log from a CSV file",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the CSV file containing the event log",
                    }
                },
                "required": ["file_path"],
            },
        ),
        Tool(
            name="get_process_summary",
            description="Get high-level summary statistics about the loaded process",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="discover_dfg",
            description="Discover the directly-follows graph with activity frequencies",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="calculate_throughput_times",
            description="Calculate throughput times for each activity",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="detect_rework",
            description="Detect rework patterns (repeated activities) in the process",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="check_conformance",
            description="Check conformance against a reference process model",
            inputSchema={
                "type": "object",
                "properties": {
                    "reference_model": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of activities in the reference process model",
                    }
                },
                "required": ["reference_model"],
            },
        ),
        Tool(
            name="analyze_resource_performance",
            description="Analyze performance metrics by resource",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="compare_attribute_groups",
            description="Compare process performance across different values of an attribute",
            inputSchema={
                "type": "object",
                "properties": {
                    "attribute": {
                        "type": "string",
                        "description": "Attribute to group by (e.g., 'region', 'resource')",
                    }
                },
                "required": ["attribute"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: Any) -> list[TextContent]:
    """Execute a process mining tool."""
    global current_log

    try:
        if name == "load_event_log":
            from pathlib import Path
            
            file_path = arguments["file_path"]
            allowed_dir = Path("evals/scenarios").resolve()
            requested_path = Path(file_path).resolve()
            
            try:
                if not requested_path.is_relative_to(allowed_dir):
                    return [
                        TextContent(
                            type="text",
                            text=json.dumps({"error": "Path must be within evals/scenarios directory"}),
                        )
                    ]
            except (ValueError, AttributeError):
                return [
                    TextContent(
                        type="text",
                        text=json.dumps({"error": "Invalid path"}),
                    )
                ]
            
            df = pd.read_csv(file_path)
            current_log = ProcessMiningTools(df)
            result = {
                "status": "loaded",
                "num_cases": len(df["case_id"].unique()),
                "num_events": len(df),
            }

        elif current_log is None:
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": "No event log loaded. Use load_event_log first."}),
                )
            ]

        elif name == "get_process_summary":
            result = current_log.get_process_summary()

        elif name == "discover_dfg":
            result = current_log.discover_dfg()

        elif name == "calculate_throughput_times":
            result = current_log.calculate_throughput_times()

        elif name == "detect_rework":
            result = current_log.detect_rework()

        elif name == "check_conformance":
            result = current_log.check_conformance(arguments["reference_model"])

        elif name == "analyze_resource_performance":
            result = current_log.analyze_resource_performance()

        elif name == "compare_attribute_groups":
            result = current_log.compare_attribute_groups(arguments["attribute"])

        else:
            result = {"error": f"Unknown tool: {name}"}

        return [TextContent(type="text", text=json.dumps(result, indent=2, default=str))]

    except Exception as e:
        return [TextContent(type="text", text=json.dumps({"error": str(e)}))]


async def main():
    """Run the MCP server."""
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
