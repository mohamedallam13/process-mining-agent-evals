"""Process mining tools using pm4py and pandas."""

import pandas as pd
import pm4py
from typing import Dict, List, Any, Optional
from datetime import timedelta


class ProcessMiningTools:
    """Collection of process mining analysis tools."""

    def __init__(self, event_log: pd.DataFrame):
        """Initialize with an event log.

        Expected columns: case_id, activity, timestamp, resource, [other attributes]
        """
        self.event_log = event_log.copy()
        self.event_log["timestamp"] = pd.to_datetime(self.event_log["timestamp"])
        self.event_log = self.event_log.sort_values(["case_id", "timestamp"]).reset_index(drop=True)

        self.pm4py_log = pm4py.format_dataframe(
            self.event_log,
            case_id="case_id",
            activity_key="activity",
            timestamp_key="timestamp",
        )

    def discover_dfg(self) -> Dict[str, Any]:
        """Discover directly-follows graph with frequencies."""
        dfg, start_activities, end_activities = pm4py.discover_dfg(self.pm4py_log)

        edges = [
            {"from": edge[0], "to": edge[1], "count": int(freq)} for edge, freq in dfg.items()
        ]

        edges_sorted = sorted(edges, key=lambda x: x["count"], reverse=True)

        return {
            "edges": edges_sorted,
            "start_activities": {k: int(v) for k, v in start_activities.items()},
            "end_activities": {k: int(v) for k, v in end_activities.items()},
            "total_cases": len(self.event_log["case_id"].unique()),
        }

    def calculate_throughput_times(self) -> Dict[str, Any]:
        """Calculate throughput times per activity."""
        activity_times = []

        for activity in self.event_log["activity"].unique():
            activity_events = self.event_log[self.event_log["activity"] == activity]

            case_times = []
            for case_id in activity_events["case_id"].unique():
                case_events = self.event_log[self.event_log["case_id"] == case_id].sort_values(
                    "timestamp"
                )

                activity_idx = case_events[case_events["activity"] == activity].index
                if len(activity_idx) == 0:
                    continue

                activity_time = case_events.loc[activity_idx[0], "timestamp"]
                next_events = case_events.loc[activity_idx[0] + 1 :]

                if len(next_events) > 0:
                    next_time = next_events.iloc[0]["timestamp"]
                    duration = (next_time - activity_time).total_seconds() / 60
                    case_times.append(duration)

            if case_times:
                activity_times.append(
                    {
                        "activity": activity,
                        "count": len(case_times),
                        "avg_duration_minutes": round(sum(case_times) / len(case_times), 2),
                        "median_duration_minutes": round(
                            sorted(case_times)[len(case_times) // 2], 2
                        ),
                        "max_duration_minutes": round(max(case_times), 2),
                        "min_duration_minutes": round(min(case_times), 2),
                    }
                )

        return {
            "activity_throughput_times": sorted(
                activity_times, key=lambda x: x["avg_duration_minutes"], reverse=True
            )
        }

    def detect_rework(self) -> Dict[str, Any]:
        """Detect rework patterns (repeated activities in cases)."""
        rework_cases = []

        for case_id in self.event_log["case_id"].unique():
            case_events = self.event_log[self.event_log["case_id"] == case_id]
            activities = case_events["activity"].tolist()

            seen = set()
            repeated = []
            for activity in activities:
                if activity in seen:
                    repeated.append(activity)
                seen.add(activity)

            if repeated:
                rework_cases.append({"case_id": case_id, "repeated_activities": repeated})

        total_cases = len(self.event_log["case_id"].unique())
        rework_rate = len(rework_cases) / total_cases if total_cases > 0 else 0

        activity_rework = {}
        for case in rework_cases:
            for activity in case["repeated_activities"]:
                activity_rework[activity] = activity_rework.get(activity, 0) + 1

        return {
            "rework_rate": round(rework_rate, 3),
            "total_cases": total_cases,
            "cases_with_rework": len(rework_cases),
            "activity_rework_counts": dict(
                sorted(activity_rework.items(), key=lambda x: x[1], reverse=True)
            ),
            "sample_rework_cases": rework_cases[:5],
        }

    def check_conformance(self, reference_model: List[str]) -> Dict[str, Any]:
        """Check conformance against a reference process model."""
        violations = []

        for case_id in self.event_log["case_id"].unique():
            case_events = self.event_log[self.event_log["case_id"] == case_id]
            activities = case_events["activity"].tolist()

            cleaned_activities = []
            for act in activities:
                if "(Rework)" not in act:
                    cleaned_activities.append(act)

            missing_steps = []
            for step in reference_model:
                if step not in cleaned_activities:
                    missing_steps.append(step)

            unexpected_steps = []
            for activity in set(cleaned_activities):
                if activity not in reference_model:
                    unexpected_steps.append(activity)

            if missing_steps or unexpected_steps:
                violations.append(
                    {
                        "case_id": case_id,
                        "missing_steps": missing_steps,
                        "unexpected_steps": unexpected_steps,
                    }
                )

        total_cases = len(self.event_log["case_id"].unique())
        conformance_rate = (
            (total_cases - len(violations)) / total_cases if total_cases > 0 else 0
        )

        return {
            "conformance_rate": round(conformance_rate, 3),
            "total_cases": total_cases,
            "violating_cases": len(violations),
            "reference_model": reference_model,
            "sample_violations": violations[:5],
        }

    def analyze_resource_performance(self) -> Dict[str, Any]:
        """Analyze performance by resource."""
        resource_stats = []

        for resource in self.event_log["resource"].unique():
            resource_events = self.event_log[self.event_log["resource"] == resource]

            case_durations = []
            for case_id in resource_events["case_id"].unique():
                case_events = self.event_log[self.event_log["case_id"] == case_id].sort_values(
                    "timestamp"
                )
                if len(case_events) > 1:
                    duration = (
                        case_events.iloc[-1]["timestamp"] - case_events.iloc[0]["timestamp"]
                    ).total_seconds() / 60
                    case_durations.append(duration)

            if case_durations:
                resource_stats.append(
                    {
                        "resource": resource,
                        "num_activities": len(resource_events),
                        "num_cases_involved": len(resource_events["case_id"].unique()),
                        "avg_case_duration_minutes": round(
                            sum(case_durations) / len(case_durations), 2
                        ),
                    }
                )

        return {
            "resource_performance": sorted(
                resource_stats, key=lambda x: x["avg_case_duration_minutes"], reverse=True
            )
        }

    def compare_attribute_groups(self, attribute: str) -> Dict[str, Any]:
        """Compare process performance across different attribute values (e.g., region)."""
        if attribute not in self.event_log.columns:
            return {"error": f"Attribute '{attribute}' not found in event log"}

        group_stats = []

        for value in self.event_log[attribute].unique():
            group_events = self.event_log[self.event_log[attribute] == value]
            cases = group_events["case_id"].unique()

            case_durations = []
            for case_id in cases:
                case_events = self.event_log[self.event_log["case_id"] == case_id].sort_values(
                    "timestamp"
                )
                if len(case_events) > 1:
                    duration = (
                        case_events.iloc[-1]["timestamp"] - case_events.iloc[0]["timestamp"]
                    ).total_seconds() / 60
                    case_durations.append(duration)

            if case_durations:
                group_stats.append(
                    {
                        f"{attribute}_value": str(value),
                        "num_cases": len(cases),
                        "avg_duration_minutes": round(sum(case_durations) / len(case_durations), 2),
                        "median_duration_minutes": round(
                            sorted(case_durations)[len(case_durations) // 2], 2
                        ),
                    }
                )

        return {
            "attribute": attribute,
            "groups": sorted(group_stats, key=lambda x: x["avg_duration_minutes"], reverse=True),
        }

    def get_process_summary(self) -> Dict[str, Any]:
        """Get high-level process summary statistics."""
        num_cases = len(self.event_log["case_id"].unique())
        num_events = len(self.event_log)
        num_activities = len(self.event_log["activity"].unique())
        num_resources = len(self.event_log["resource"].unique())

        case_durations = []
        for case_id in self.event_log["case_id"].unique():
            case_events = self.event_log[self.event_log["case_id"] == case_id]
            if len(case_events) > 1:
                duration = (
                    case_events["timestamp"].max() - case_events["timestamp"].min()
                ).total_seconds() / 60
                case_durations.append(duration)

        return {
            "num_cases": num_cases,
            "num_events": num_events,
            "num_activities": num_activities,
            "num_resources": num_resources,
            "avg_case_duration_minutes": (
                round(sum(case_durations) / len(case_durations), 2) if case_durations else 0
            ),
            "activities": sorted(self.event_log["activity"].unique().tolist()),
            "resources": sorted(self.event_log["resource"].unique().tolist()),
            "time_range": {
                "start": str(self.event_log["timestamp"].min()),
                "end": str(self.event_log["timestamp"].max()),
            },
        }
