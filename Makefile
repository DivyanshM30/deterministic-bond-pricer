IMAGE := yubi-bond-engine:1.0
DOCKER_RUN := docker run --rm --network=none $(IMAGE)

.PHONY: build test test-local run clean

build:
	docker build -t $(IMAGE) .

test: build
	$(DOCKER_RUN) pytest -q

test-local:
	PYTHONPATH=src python -m pytest -q

run: build
	$(DOCKER_RUN) sh -c "pytest -q -m 'not slow' && python -m yubi_bonds.benchmark && python -m yubi_bonds.cli --sample"

clean:
	rm -rf .pytest_cache .hypothesis output
	find src tests -name "__pycache__" -type d -exec rm -rf {} +
