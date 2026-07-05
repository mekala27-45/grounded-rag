.DEFAULT_GOAL := help
IMAGE := grounded-rag:latest

.PHONY: help
help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

.PHONY: setup
setup:  ## Install dev deps + package
	python -m pip install -U pip
	python -m pip install -r requirements-dev.txt
	python -m pip install -e .

.PHONY: eval
eval:  ## Download SciFact, build the index, run the retrieval eval
	python -m grounded_rag.scripts_entry eval

.PHONY: serve
serve:  ## Run the FastAPI server
	uvicorn grounded_rag.api.app:app --host 0.0.0.0 --port 8000

.PHONY: ui
ui:  ## Run the Streamlit UI (needs requirements-ui.txt)
	streamlit run ui/streamlit_app.py

.PHONY: test
test:  ## Run offline tests with coverage
	pytest -m "not integration" --cov --cov-report=term-missing

.PHONY: lint
lint:  ## ruff + black --check + mypy
	ruff check src tests
	black --check src tests
	mypy

.PHONY: format
format:  ## Auto-format
	ruff check --fix src tests
	black src tests

.PHONY: docker-build
docker-build:  ## Build the image
	docker build -t $(IMAGE) .

.PHONY: up
up:  ## docker compose: qdrant + api (+ optional ollama)
	docker compose up --build
