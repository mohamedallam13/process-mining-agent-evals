.PHONY: help install test demo sandbox clean

help:
	@echo "process-mining-agent-evals - process-mining agent and evaluation harness"
	@echo ""
	@echo "Available targets:"
	@echo "  install    - Install dependencies"
	@echo "  test       - Run unit tests"
	@echo "  demo       - Run evaluation in mock mode (no API keys needed)"
	@echo "  sandbox    - Run evaluation in secure Docker sandbox"
	@echo "  clean      - Remove generated files"

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --cov=src/pm_agent_evals --cov-report=term-missing

demo:
	@echo "Generating test scenarios..."
	@PYTHONPATH=$$PWD/src python3 src/pm_agent_evals/data_generator.py
	@echo ""
	@echo "Running evaluation in mock mode..."
	@PYTHONPATH=$$PWD/src python3 evals/eval_harness.py
	@echo ""
	@echo "✅ Demo complete! Check evals/RESULTS.md"

held-out:
	@echo "Generating held-out test set..."
	@PYTHONPATH=$$PWD/src python3 src/pm_agent_evals/data_generator.py --held-out
	@echo "✅ Held-out set generated in evals/held_out/"

sandbox:
	@mkdir -p evals/results && chmod a+rwx evals/results
	@echo "Building secure sandbox container..."
	@cd sandbox && docker compose build
	@echo ""
	@echo "Running evaluation in sandboxed environment..."
	@cd sandbox && docker compose run --rm pm-agent-sandbox
	@echo ""
	@echo "✅ Sandbox evaluation complete!"

clean:
	rm -rf evals/scenarios/*.csv evals/scenarios/*.json
	rm -rf evals/results/*
	rm -rf __pycache__ **/__pycache__ .pytest_cache
	rm -rf .coverage htmlcov
	find . -type d -name "*.egg-info" -exec rm -rf {} + || true
