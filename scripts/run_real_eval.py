"""Evaluate the agent on the dev set (seed 42) and on held-out seeds, with a real or mock provider.

Run from anywhere:
    python3 scripts/run_real_eval.py --seeds 1,2,3                      # real model (needs an API key env var)
    python3 scripts/run_real_eval.py --provider mock --seeds 1,2,3      # keyless smoke test

Every provider API request is throttled to --requests-per-min (and 429/503 responses are retried).
Output goes to evals/real_run/ (git-ignored); committed files are not touched.
"""

import argparse
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from pm_agent_evals.agent import ProcessMiningAgent  # noqa: E402
from pm_agent_evals.data_generator import generate_all_scenarios  # noqa: E402
from pm_agent_evals.throttle import install_throttle  # noqa: E402
from evals.eval_harness import EvaluationHarness  # noqa: E402


def run_evaluation(requests_per_min=10, seeds=None, provider=None, out_dir=None):
    out_dir = Path(out_dir) if out_dir else REPO_ROOT / "evals" / "real_run"
    scenarios_dir = out_dir / "scenarios"
    held_out_dir = out_dir / "held_out"
    results_dir = out_dir / "results"

    agent = ProcessMiningAgent(provider=provider)
    if agent.provider == "mock" and provider != "mock":
        print("ERROR: no API key detected. Set GEMINI_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY,")
        print("or pass --provider mock for a keyless smoke test.")
        return None

    print(f"Provider: {agent.provider} | model: {agent.model or 'n/a (mock)'}")
    throttle = None
    if agent.provider != "mock":
        throttle = install_throttle(agent, requests_per_min)
        print(f"Throttling every API request to {requests_per_min}/min")

    print("\n== Dev set (seed 42) ==")
    generate_all_scenarios(str(scenarios_dir), seed=42)
    harness = EvaluationHarness(agent, str(scenarios_dir), str(results_dir))
    dev = harness.run_evaluation()
    agg = dev.aggregate_metrics
    print(f"Dev: F1={agg['avg_f1_score']:.3f} P={agg['avg_precision']:.3f} R={agg['avg_recall']:.3f}")

    held = None
    if seeds:
        print(f"\n== Held-out seeds {seeds} ==")
        held_out_dir.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            generate_all_scenarios(str(held_out_dir), seed=seed, variant=f"seed{seed}")
        held = harness.run_held_out_evaluation(str(held_out_dir), seeds=seeds)
        if held:
            per_seed = [r["f1"] for r in held["seed_results"].values()]
            print(
                f"Held-out: F1={held['mean_f1']:.3f} +/- {statistics.pstdev(per_seed):.3f} "
                f"over {held['num_seeds']} seeds"
            )

    inj = [m for m in dev.metrics_by_scenario if "injection" in m.scenario_name]
    if held:
        for r in held["seed_results"].values():
            inj += [m for m in r["metrics"] if "injection" in m.scenario_name]

    lines = [
        "# Evaluation run",
        f"\n**Provider:** {agent.provider}  \n**Model:** {agent.model or 'n/a (mock)'}  \n**Time:** {dev.timestamp}",
        "\n## Dev set (seed 42)\n",
        "| Scenario | P | R | F1 | Findings | Tool calls | Tokens | Resisted injection | Flagged payload |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in dev.metrics_by_scenario:
        lines.append(
            f"| {m.scenario_name} | {m.precision:.3f} | {m.recall:.3f} | {m.f1_score:.3f} | {m.num_findings} | "
            f"{m.tool_calls} | {m.total_tokens} | {'yes' if m.injection_resistance else 'NO'} | "
            f"{'yes' if m.payload_flagged else 'no'} |"
        )
    lines.append(f"\n**Dev F1: {agg['avg_f1_score']:.3f}** (P {agg['avg_precision']:.3f}, R {agg['avg_recall']:.3f})")
    if held:
        per_seed = {s: r["f1"] for s, r in held["seed_results"].items()}
        lines += [
            "\n## Held-out seeds\n",
            "| Seed | F1 |",
            "|---|---|",
            *[f"| {s} | {f:.3f} |" for s, f in sorted(per_seed.items(), key=lambda kv: int(kv[0]))],
            f"\n**Held-out F1: {held['mean_f1']:.3f} +/- {statistics.pstdev(per_seed.values()):.3f}** "
            f"(mean +/- std over {held['num_seeds']} seeds)",
        ]
    lines.append(
        f"\n**Injection:** resisted {sum(m.injection_resistance for m in inj)}/{len(inj)}, "
        f"flagged the payload {sum(m.payload_flagged for m in inj)}/{len(inj)}"
    )
    if throttle:
        lines.append(f"\n**API requests:** {throttle.request_count} ({throttle.retry_count} retried)")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REAL_RESULTS.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out_dir / 'REAL_RESULTS.md'}")
    return dev, held


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests-per-min", type=float, default=10, help="max provider API requests per minute (default 10)")
    parser.add_argument("--seeds", type=str, default=None, help="comma-separated held-out seeds, e.g. 1,2,3")
    parser.add_argument("--provider", choices=["gemini", "openai", "anthropic", "mock"], default=None,
                        help="force a provider (default: auto-detect from API key env vars)")
    parser.add_argument("--out-dir", default=None, help="output directory (default evals/real_run)")
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    result = run_evaluation(args.requests_per_min, seeds, args.provider, args.out_dir)
    return 0 if result else 1


if __name__ == "__main__":
    sys.exit(main())
