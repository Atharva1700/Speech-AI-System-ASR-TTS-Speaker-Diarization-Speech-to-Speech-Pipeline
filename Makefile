.PHONY: install smoke-test test test-network lint clean

install:
	python -m venv .venv
	. .venv/bin/activate; pip install --upgrade pip; pip install -r requirements.txt

smoke-test:
	python tests/run_smoke_test.py

test:
	pytest tests/ -v -m "not requires_network"

test-network:
	pytest tests/ -v -m requires_network

test-all:
	pytest tests/ -v

lint:
	python -m py_compile $$(find . -name "*.py" -not -path "./.venv/*")

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache
