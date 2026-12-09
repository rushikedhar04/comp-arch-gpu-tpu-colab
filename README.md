# Comparing GPUs and TPUs on Google Colab

**Computer Architecture — Assessment 2 (Experiment)**
Rushi Kedhar Konduru · PeopleSoft ID 2481344

Benchmarks of a **Tesla T4 GPU** vs a **TPU v5e-1** on Google Colab, plus a
Gemma 3 1B LoRA fine-tune.

## Contents
- `report-colab-gpu-tpu-konduru.pdf` — the full report (method, results, analysis).
- `colab_gpu_tpu_all.py` — one script that runs all three parts and saves the results.
- `results_matmul.csv`, `results_cnn.csv`, `results_precision.csv` — Part 1 & 2 data.
- `results_gemma_Tesla_T4.json` — Part 3 (Gemma LoRA) results and before/after samples.
- `fig_matmul.png`, `fig_cnn.png` — the figures used in the report.
- `colab_gpu_tpu_benchmark.ipynb` — the original starter notebook.

## Results at a glance
- **Part 1 (matmul):** TPU v5e-1 reached ~174.6 bf16 TFLOPS at n=8192 (~89% of peak); T4 ~5 TFLOPS.
- **Part 2 (CNN):** at batch 512 the TPU led ~2.6× (110k vs 42k images/s) and scaled 2.9–3.4× from batch 128→512; the T4 barely scaled.
- **Part 3 (Gemma 3 1B LoRA, T4):** 363 s/epoch, 339 ms/step, 755 tokens/s, 6.43 GB peak, final loss 0.744. TPU LoRA run did not complete on Colab.

## How to run
On a Colab **T4 GPU** (and/or **v5e-1 TPU**) runtime:
```
%run colab_gpu_tpu_all.py
```
Part 3 needs the Gemma license accepted on Kaggle and `KAGGLE_USERNAME` / `KAGGLE_KEY` in Colab Secrets.
