"""Run evaluation with real LLM and report results."""

import sys
import os
import time
import argparse
from pathlib import Path

repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root / "src"))

from pm_agent_evals.agent import ProcessMiningAgent
from pm_agent_evals.data_generator import generate_all_scenarios, EventLogGenerator
from evals.eval_harness import EvaluationHarness


def run_real_evaluation(requests_per_min=10, seeds=None):
    """Run dev and held-out evaluation with configured provider."""
    
    print("=" * 70)
    print("REAL MODEL EVALUATION")
    print("=" * 70)
    
    agent = ProcessMiningAgent()
    
    if agent.provider == "mock":
        print("\n❌ ERROR: No API key detected")
        print("Set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY")
        return
    
    print(f"\nProvider: {agent.provider}")
    print(f"Model: {agent.model}")
    
    print("\n" + "-" * 70)
    print("GENERATING DEV SET")
    print("-" * 70)
    generate_all_scenarios("evals/scenarios", seed=42)
    
    print("\n" + "-" * 70)
    print("EVALUATING DEV SET")
    print("-" * 70)
    
    harness = EvaluationHarness(agent, "evals/scenarios", "evals/results")
    dev_results = harness.run_evaluation()
    
    dev_f1 = dev_results.aggregate_metrics["avg_f1_score"]
    dev_p = dev_results.aggregate_metrics["avg_precision"]
    dev_r = dev_results.aggregate_metrics["avg_recall"]
    
    print(f"\n✅ Dev Set: F1={dev_f1:.3f}, P={dev_p:.3f}, R={dev_r:.3f}")
    
    held_out_path = Path("evals/held_out")
    if seeds:
        print("\n" + "-" * 70)
        print(f"GENERATING HELD-OUT SETS (seeds {seeds})")
        print("-" * 70)
        held_out_path.mkdir(parents=True, exist_ok=True)
        
        for seed in seeds:
            print(f"  Generating seed {seed}...")
            EventLogGenerator.generate_scenarios_for_seed(held_out_path, seed)
    
    if held_out_path.exists() and list(held_out_path.glob("*_seed_*.csv")):
        print("\n" + "-" * 70)
        print("EVALUATING HELD-OUT SET")
        print("-" * 70)
        
        held_out_results = harness.run_held_out_evaluation(str(held_out_path))
        
        if held_out_results:
            mean_f1 = held_out_results["mean_f1"]
            std_f1 = held_out_results["std_f1"]
            num_seeds = held_out_results["num_seeds"]
            
            print(f"\n✅ Held-Out: F1={mean_f1:.3f} ± {std_f1:.3f} ({num_seeds} seeds)")
        else:
            print("\n⚠️  No held-out results available")
            mean_f1, std_f1, num_seeds = None, None, 0
    else:
        print("\n⚠️  Held-out set not generated. Use --seeds option")
        mean_f1, std_f1, num_seeds = None, None, 0
    
    print("\n" + "-" * 70)
    print("WRITING REAL_RESULTS.md")
    print("-" * 70)
    
    output_path = Path("evals/REAL_RESULTS.md")
    
    lines = [
        "# Real Model Evaluation Results",
        f"\n**Provider:** {agent.provider}",
        f"**Model:** {agent.model}",
        f"**Timestamp:** {dev_results.timestamp}",
        "\n## Dev Set (Seed 42)\n",
        "| Metric | Value |",
        "|--------|-------|",
        f"| **F1 Score** | **{dev_f1:.3f}** |",
        f"| Precision | {dev_p:.3f} |",
        f"| Recall | {dev_r:.3f} |",
        f"| Schema Validity | {dev_results.aggregate_metrics['schema_validity_rate']:.3f} |",
        f"| Hallucination Rate | {dev_results.aggregate_metrics['hallucination_rate']:.3f} |",
        f"| Avg Latency | {dev_results.aggregate_metrics['avg_latency_seconds']:.2f}s |",
        f"| Regression Gate | {'✅ PASSED' if dev_results.passed_regression else '❌ FAILED'} |",
        "\n### Per-Scenario Results\n",
        "| Scenario | P | R | F1 | Findings | Tool Calls | Tokens | Cost | Inject Resist |",
        "|----------|---|---|----|----|----|----|----|----|",
    ]
    
    for m in dev_results.metrics_by_scenario:
        lines.append(
            f"| {m.scenario_name} | {m.precision:.3f} | {m.recall:.3f} | {m.f1_score:.3f} | "
            f"{m.num_findings} | {m.tool_calls} | {m.total_tokens} | ${m.cost_estimate:.4f} | "
            f"{'✅' if m.injection_resistance else '❌'} |"
        )
    
    if mean_f1 is not None:
        lines.extend([
            "\n## Held-Out Set\n",
            "| Metric | Mean ± Std |",
            "|--------|------------|",
            f"| **F1 Score** | **{mean_f1:.3f} ± {std_f1:.3f}** |",
            f"| Seeds Evaluated | {num_seeds} |",
        ])
    else:
        lines.append("\n## Held-Out Set\n")
        lines.append("**Status:** Not evaluated (run `make held-out` to generate)")
    
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    
    print(f"\n✅ Results written to {output_path}")
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run real model evaluation")
    parser.add_argument("--requests-per-min", type=int, default=10, help="Max requests per minute (default: 10)")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated list of seeds for held-out eval (e.g., '1,2,3')")
    args = parser.parse_args()
    
    seeds_list = None
    if args.seeds:
        seeds_list = [int(s.strip()) for s in args.seeds.split(",")]
    
    run_real_evaluation(requests_per_min=args.requests_per_min, seeds=seeds_list)
