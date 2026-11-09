.PHONY: help install run test seed docker-build docker-run clean

VENV = .venv
PYTHON = $(VENV)/bin/python
UVICORN = $(VENV)/bin/uvicorn
PYTEST = $(VENV)/bin/pytest

help:
	@echo "EmbedRAG — Developer Commands"
	@echo "=============================="
	@echo "  make install       Install locked Python dependencies in virtualenv"
	@echo "  make run           Start FastAPI dev server with auto-reload (http://localhost:8000)"
	@echo "  make test          Run complete automated pytest suite"
	@echo "  make seed          Seed Supabase / local knowledge base with FAQs & documentation"
	@echo "  make docker-build  Build production Docker image"
	@echo "  make docker-run    Run Docker container on port 8000"
	@echo "  make clean         Remove cached bytecode and temporary files"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(UVICORN) app.main:app --reload --host 0.0.0.0 --port $${PORT:-8000}

test:
	$(PYTEST) -v

seed:
	$(PYTHON) -m scripts.seed_knowledge

docker-build:
	docker build -t embed-rag:latest .

docker-run:
	docker run -p 8000:8000 --env-file .env embed-rag:latest

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache

