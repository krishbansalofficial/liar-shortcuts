.PHONY: install install-cpu install-analysis lint test api api-mock docker-build docker-run docker-run-mock

IMAGE ?= liar-shortcut-audit:latest
BUNDLE ?= $(CURDIR)/artifacts/roberta_s42

install:
	python -m pip install -e ".[dev]"
# CPU-only torch (CI, laptops without CUDA), then the project.
install-cpu:
	python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
	python -m pip install -e ".[dev]"
# Extras for evaluation plots and entity masking, plus the pinned spaCy model.
install-analysis:
	python -m pip install -e ".[dev,analysis]"
	python -m spacy download en_core_web_sm-3.8.0 --direct
lint:
	ruff check src tests
test:
	HF_HUB_OFFLINE=1 pytest -q
api:
	LIAR_MODEL_BUNDLE="$${LIAR_MODEL_BUNDLE:-$(BUNDLE)}" \
	  uvicorn liar_shortcut_audit.api:app --host 0.0.0.0 --port 8000
api-mock:
	LIAR_USE_MOCK=1 uvicorn liar_shortcut_audit.api:app --host 0.0.0.0 --port 8000
docker-build:
	docker build -t $(IMAGE) .
docker-run:
	docker run --rm -p 8000:8000 -v "$(BUNDLE):/model:ro" $(IMAGE)
docker-run-mock:
	docker run --rm -p 8000:8000 -e LIAR_USE_MOCK=1 $(IMAGE)
