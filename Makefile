.PHONY: install lint test api
install:
	python -m pip install -e ".[dev]"
lint:
	ruff check src tests
test:
	pytest -q
api:
	uvicorn liar_shortcut_audit.api:app --host 0.0.0.0 --port 8000
