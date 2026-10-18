.PHONY: install test lint bench ablation calibrate clean

install:
	pip install -e ".[dev]"

test:
	pytest tests/

lint:
	ruff check .

bench:
	python benchmarks/run.py
	python benchmarks/plot_frontier.py

ablation:
	python benchmarks/accounting_ablation.py

calibrate:
	python examples/calibration_demo.py

clean:
	rm -rf .pytest_cache .ruff_cache *.egg-info build dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
