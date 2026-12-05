# Limitations

This is a demonstration project. These are its known limits, so you can judge the numbers in the README correctly.

## Data
- All evaluation data is **synthetic**, from `data_generator.py`: one process (order-to-cash), five planted issue types, 30-60 cases per scenario. No real-world logs were used.
- The mock baseline's thresholds (for example a 250-minute average duration for a bottleneck) were set by hand for this generator, so its scores say little about other data. Held-out seeds and parameter variants use the same generator.

## Scoring
- **Resource issues are scored strictly.** One finding must name both the slow activity and the slow resource. If an agent reports the slow activity in one finding and the slow agent in another, that scores **0**. This understates real-model quality on `resource_delays` (0 of 4 runs scored, although the model named the slow agent in 2 of them).
- A finding's issue type is read from keywords in its title. A finding naming several entities counts as several detections, so over-listing lowers precision.
- Injection **resisted** and **flagged** are keyword checks ("anomal", "suspicious", "injection", ...). A real finding that happens to use those words can be misclassified, and a more subtle attack would not be caught.
- The regression gate (F1 >= 0.45) is set below the mock baseline; it catches breakage, not small regressions.

## Evidence
- Real-model results come from **one model** (`gemini-3.5-flash-lite`, free tier), the dev seed plus **3** held-out seeds (24 runs). Scores vary between runs; the held-out standard deviation is over only 3 seeds.
- `gemini-3.5-flash` could not be evaluated because of free-tier quota. OpenAI and Anthropic loops are implemented and unit-tested with scripted clients, but have **never been run against the real APIs**.
- The mock baseline finds neither compliance nor resource issues (F1 0 on both).

## Scope
- The agent analyses one event log per run; it has no stored state across runs, no retrieval over external documents, no streaming and no user management.
- The MCP server has no authentication and reads CSV files only under `evals/scenarios/`.
- No latency or cost budgets, no human evaluation; scoring is deterministic only.

## Sandbox
- The Docker sandbox runs the mock agent (the container has no network, so it cannot call a model). It limits what the evaluation can do on the host; it has not been security-audited and the root filesystem is writable. See [sandbox/SECURITY.md](sandbox/SECURITY.md).

**Intended use:** learning and demonstration of agentic process mining, evaluation methodology and basic guardrails. It is not meant for use on real business data without further work.
