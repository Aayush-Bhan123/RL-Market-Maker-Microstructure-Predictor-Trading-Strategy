.PHONY: install test lint format run-interface run-strategy run-dashboard train-rl docker-build docker-run clean

install:
	pip install -r requirements.txt

test:
	python -m pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

run-interface:
	python scripts/simulator/run_interface.py

run-strategy:
	python scripts/simulator/run_strategy.py --strategy symmetric

run-dashboard:
	streamlit run dashboard/app.py

train-rl:
	python scripts/simulator/train_rl.py --episodes 1000

docker-build:
	docker build -t orderbook-simulator .

docker-run:
	docker run -p 8000:8000 orderbook-simulator

clean:
	find . -name __pycache__ -type d -not -path './.venv/*' -prune -exec rm -r {} +
	rm -rf .pytest_cache .ruff_cache
	find src scripts core -type d -empty -delete
