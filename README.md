# Yubi Fixed-Income Bond Pricing Engine

Deterministic, high-throughput bond pricing engine built for the **Yubi Engineering Campus Challenge (Problem 1)**.

## Status
Phase 0 scaffold initialized. Full architecture diagram, CLI documentation, and elasticity assumptions will be populated as modules are built.

## Quick Start

```bash
make run
```

To run the full test suite inside Docker:

```bash
make test
```

To run tests locally without Docker:

```bash
PYTHONPATH=src python -m pytest -q
```
