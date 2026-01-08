.PHONY: install test lint notebooks clean

install:
	python -m pip install --upgrade pip
	pip install -r requirements.txt
	pip install -e .

test:
	python -m unittest discover tests

lint:
	ruff check src tests experiments

notebooks:
	jupyter lab notebooks

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".ipynb_checkpoints" -prune -exec rm -rf {} +
