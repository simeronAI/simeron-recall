# Contributing to Simeron Recall

We welcome bug reports, kernel optimizations, new model-backbone verification tests, and documentation improvements.

## Development Setup

Clone the repository and install an editable development environment:

```bash
git clone https://github.com/simeronAI/simeron-recall.git
cd simeron-recall
python -m pip install --upgrade pip
pip install -e ".[dev,faiss]"
```

On NVIDIA Linux systems, add `triton` (`pip install -e ".[dev,faiss,triton]"`). On Apple Silicon macOS, install optional `mlx` separately (`pip install mlx`). To run full `Qwen/Qwen3.5-4B` GPU benchmarks (`transformers>=5.2.0`), install `pip install -e ".[dev,all]"`.

## Running Tests and Release Checks

Run the CPU-friendly unit, security, and release checks locally before opening a pull request (omit `--allow-missing-srm` when validating local `.srm` files in `artifacts_ready/`):

```bash
pytest -v tests/
python scripts/verify_release.py --allow-missing-srm
```

Verify that wheel and source distributions stay free of large `.srm` checkpoint binaries:

```bash
python -m build
```

## Pull Request Guidelines

- Keep pull requests focused and include regression tests in `tests/test_simeron_recall.py` for behavioral or kernel changes.
- Preserve zero-pickle safety for `.srm` v2 serialization (`safetensors` and `SRM2ENC` `AES-256-GCM`).
- Do not commit `.srm` checkpoint artifacts to this GitHub repository. Pre-packed checkpoints belong on Hugging Face Hub (`SimeronAI/simeron-recall`).
- Report security issues privately as described in [SECURITY.md](SECURITY.md) rather than opening a public issue.
