# ISKRA GLOBAL – Reproducible AI Reasoning and GPU Benchmark

A standalone, public research demonstrator using only synthetic inputs. It does not contain the ISKRA GLOBAL platform, customer code, proprietary workflows, credentials or personal data.

## Running

Use Python 3.10+ and the notebook's declared dependencies:

```bash
python -m pip install "marimo==0.26.1" "numpy>=1.26,<3" "pandas>=2,<4" "altair>=5,<7"
marimo edit iskra_global_reproducible_benchmark.py
```

Open the notebook and select **Run bounded benchmark now**. For optional GPU measurements, use an existing compatible CUDA-enabled PyTorch installation and an authorized GPU allocation. No downloading models, paid API calls or background jobs are initiated by the notebook.

- 12 synthetic reasoning tasks and exact integer verification.
- Baseline algorithms are not LLMs. Optional synthetic model-answer CSV files can be scored, with provenance and coverage reported separately.
- Pairwise correlation of error indicators is described, not treated as a significance test.
- Seeded matrix multiplication measures CPU/CUDA kernel performance, with 16 reference entries checked in float64. This is not a measurement of LLM tokens per second.
- Model memory figures are arithmetic lower bounds, not actual VRAM measurements.
- Blackwell and LLM measurements remain pending authorized allocation and separate experiments.

Only this standalone demonstration is intended for publication. No rights to other projects or the underlying ISKRA GLOBAL platform are included.
