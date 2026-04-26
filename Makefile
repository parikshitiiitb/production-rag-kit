.PHONY: install test lint typecheck eval ingest serve clean

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --tb=short --cov=rag --cov-report=term-missing

lint:
	ruff check rag/ evals/ tests/

typecheck:
	mypy rag/ --ignore-missing-imports

eval:
	python -m evals.run_evals \
		--config config/default.yaml \
		--adversarial-set evals/adversarial_set.json \
		--output-dir evals/results/

ingest:
	python -m rag.ingest \
		--docs ./sample-docs \
		--collection demo_kb \
		--weaviate-url $${WEAVIATE_URL:-http://localhost:8080}

serve:
	uvicorn rag.serve:app \
		--host 0.0.0.0 \
		--port 8080 \
		--reload

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	rm -rf .coverage htmlcov/ evals/results/
