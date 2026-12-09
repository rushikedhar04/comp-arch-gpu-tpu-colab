# Computer Architecture — Assessment 2 (Experiments)

**Rushi Kedhar Konduru · PeopleSoft ID 2481344**

This submission covers the two experiments in the assignment.

## 1. Meltdown & Spectre  → `1-meltdown-spectre/`  (submit to GitHub)
- `report-meltdown-spectre-konduru.pdf` — the report (explanation, setup,
  results, screenshots, fixes).
- `README.md` — same report in Markdown (this is the file GitHub renders).
- `screenshots/` — the terminal captures used in the report.

Both reference exploits (IAIK/meltdown and flxwu/spectre-attack-demo) were built
and run on a Linux VM. **Result:** Meltdown is *Not affected* on the test CPU
(hardware-fixed, no leak); the Spectre v1 PoC does leak recognisable fragments of
the in-memory secret after tuning the cache threshold and averaging runs. Both
outcomes are documented honestly with real output.

## 2. Colab GPU vs TPU  → `2-colab-gpu-tpu/`  (submit to the course Team)
- `colab_gpu_tpu_all.py` — **the Python file**: runs Parts 1, 2 and 3 and writes
  all result files (CSVs + JSON + log + the Part 1 plot).
- `report-colab-gpu-tpu-konduru.pdf` — the report. All analysis is written; the
  measured-number cells are marked `___` for you to fill from your runs.
- `colab_gpu_tpu_benchmark.ipynb` — the original starter notebook (kept for
  reference).

**To finish Part 2's report:** run `colab_gpu_tpu_all.py` once on a **T4 GPU**
Colab runtime and once on a **v5e-1 TPU** runtime (`%run colab_gpu_tpu_all.py`),
then copy the numbers it prints into the `___` cells and drop `comparison.png`
into the Part 1 figure slot. The benchmark numbers must come from the real
accelerators, so they are left for your runs rather than invented.
