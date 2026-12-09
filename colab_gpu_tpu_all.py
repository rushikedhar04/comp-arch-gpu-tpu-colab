"""
Computer Architecture - Assessment 2
Experiment: Comparing GPUs and TPUs on Google Colab
Author: Rushi Kedhar Konduru (PeopleSoft ID 2481344)

One file that runs all three parts of the assignment on whatever accelerator
the Colab runtime has:

  Part 1  Matrix-multiply microbenchmark (fp32-highest, fp32-default, bf16)
  Part 2  CNN training on CIFAR-10 (Flax NNX), fp32/bf16 x batch 128/512
  Part 3  LoRA fine-tuning of Gemma 3 1B (KerasHub, JAX backend)

Parts 1 and 2 are the starter notebook's code, unchanged in what they measure.
Part 3 follows Google's "Fine-tune Gemma in Keras using LoRA" tutorial and adds
timing (first step vs steady state), peak device memory and before/after samples.

HOW TO RUN (once on a T4 GPU runtime, once on a v5e-1 TPU runtime)
  1. Runtime -> Change runtime type -> T4 GPU (or v5e-1 TPU).
  2. Kaggle: accept the Gemma license. Colab Secrets (key icon): add
     KAGGLE_USERNAME and KAGGLE_KEY, and switch "Notebook access" on for both.
  3. Upload this file in the Files panel, then in a cell run:
         %run colab_gpu_tpu_all.py
     (use %run, not !python, so Colab Secrets are readable)
  4. When it finishes, the result files are downloaded automatically:
         results_matmul_<device>.csv, results_cnn_<device>.csv,
         results_gemma_<device>.json, run_log_<device>.txt

Options (set before %run, e.g.  %env PARTS=1,2):
  PARTS        which parts to run, default "1,2,3"
  BENCH_QUICK  "1" = tiny sizes for a smoke test only
  CU_PER_HOUR  compute units per hour from Colab's Resources panel (for cost/epoch)
  GEMMA_SEQ_LEN / GEMMA_BATCH / GEMMA_N_EXAMPLES  shrink Part 3 if memory runs out
"""

# Keras must see the backend before it is imported anywhere.
import os
os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "1.00")

import sys, time, json, datetime, platform, functools, importlib.util, subprocess, traceback


# --------------------------------------------------------------------------
# Logging: everything printed also goes to run_log_<device>.txt for the report
# --------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
    def flush(self):
        for st in self.streams:
            st.flush()


def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


# Flax / Optax are normally preinstalled. Install only if missing, never upgrade JAX.
for _pkg in ("flax", "optax"):
    if importlib.util.find_spec(_pkg) is None:
        _pip(_pkg)

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

# Flax/Optax are only needed for Part 2 (CNN). Import them lazily so a Flax<->JAX
# version clash (e.g. "cannot import name 'mutable_array'") cannot block Parts 1 or 3.
try:
    import flax
    import optax
    from flax import nnx
    _FLAX_OK = True
except Exception as _flax_err:
    flax = optax = nnx = None
    _FLAX_OK = False
    print("Note: Flax/Optax not available, Part 2 will be skipped if requested:",
          type(_flax_err).__name__)

PARTS = {p.strip() for p in os.environ.get("PARTS", "1,2,3").split(",") if p.strip()}
QUICK = os.environ.get("BENCH_QUICK", "0") == "1"

# --------------------------------------------------------------------------
# 0. Environment
# --------------------------------------------------------------------------
dev = jax.devices()[0]
PLATFORM = dev.platform                      # 'cpu' | 'gpu' | 'tpu'
DEVICE_KIND = dev.device_kind                # e.g. 'Tesla T4', 'TPU v5 lite'
TAG = DEVICE_KIND.replace(" ", "_")
RUN_ID = f"{TAG}_{datetime.datetime.now():%Y%m%d_%H%M%S}"

LOG_PATH = f"run_log_{TAG}.txt"
_log_file = open(LOG_PATH, "a")
sys.stdout = _Tee(sys.__stdout__, _log_file)

ENV = dict(
    run_id=RUN_ID, platform=PLATFORM, device_kind=DEVICE_KIND,
    n_devices=jax.device_count(),
    jax=jax.__version__,
    flax=(flax.__version__ if _FLAX_OK else "n/a"),
    optax=(optax.__version__ if _FLAX_OK else "n/a"),
    python=platform.python_version(),
    colab_runtime=os.environ.get("COLAB_RELEASE_TAG", "n/a"),
)

print("=" * 78)
print("ENVIRONMENT")
print("=" * 78)
for k, v in ENV.items():
    print(f"{k:>14}: {v}")
print(f"{'jax.devices()':>14}: {jax.devices()}")
if PLATFORM == "gpu":
    try:
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    except Exception:
        pass
print("Colab TPUs are single-chip (v5e-1, v6e-1), so n_devices = 1 is expected.\n")

# Dense vendor peaks in TFLOPS (bf16/fp16 tensor, fp32 non-tensor). Cite the datasheets in the report.
PEAK_TFLOPS = {
    "t4":          {"bf16": 65.0,  "fp32": 8.1},    # fp16 tensor cores; no native bf16
    "l4":          {"bf16": 121.0, "fp32": 30.3},
    "a100":        {"bf16": 312.0, "fp32": 19.5},
    "h100":        {"bf16": 989.0, "fp32": 67.0},
    "tpu v5 lite": {"bf16": 197.0, "fp32": None},   # v5e
    "tpu v6 lite": {"bf16": 918.0, "fp32": None},   # v6e (Trillium)
}


def peak_for(kind, key):
    k = kind.lower()
    for name, d in PEAK_TFLOPS.items():
        if name in k:
            return d.get(key)
    return None


def device_peak_mem_gb():
    """Peak bytes in use on the accelerator, if the backend reports it."""
    try:
        st = jax.devices()[0].memory_stats() or {}
        b = st.get("peak_bytes_in_use") or st.get("bytes_in_use")
        return round(b / 1e9, 3) if b else None
    except Exception:
        return None


def append_csv(rows, path):
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    return df


def time_call(f, *args, iters=10):
    """First call = trace + XLA compile + run (reported separately).
    Then one more warm-up, then `iters` timed calls; returns the median."""
    t0 = time.perf_counter(); jax.block_until_ready(f(*args)); first = time.perf_counter() - t0
    jax.block_until_ready(f(*args))
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); jax.block_until_ready(f(*args)); ts.append(time.perf_counter() - t0)
    return first, float(np.median(ts)), float(np.std(ts))


MATMUL_CSV = f"results_matmul_{TAG}.csv"
CNN_CSV = f"results_cnn_{TAG}.csv"
GEMMA_JSON = f"results_gemma_{TAG}.json"


# --------------------------------------------------------------------------
# Part 1. Matrix-multiply microbenchmark
# --------------------------------------------------------------------------
def part1():
    print("=" * 78)
    print("PART 1 - MATMUL MICROBENCHMARK")
    print("=" * 78)

    # 1a. Why block_until_ready() is needed (JAX dispatch is asynchronous)
    n = 512 if QUICK else 4096
    a = jax.random.normal(jax.random.key(0), (n, n), jnp.float32)
    mm = jax.jit(lambda x, y: x @ y)
    jax.block_until_ready(mm(a, a))                      # compile first
    t0 = time.perf_counter(); out = mm(a, a); t_async = time.perf_counter() - t0
    jax.block_until_ready(out)
    t0 = time.perf_counter(); jax.block_until_ready(mm(a, a)); t_sync = time.perf_counter() - t0
    print(f"[async demo n={n}] without block_until_ready: {t_async*1e3:8.3f} ms (dispatch only)")
    print(f"[async demo n={n}] with    block_until_ready: {t_sync*1e3:8.3f} ms (actual work)\n")

    # 1b. Sweep
    sizes = [256, 512] if QUICK else [1024, 2048, 4096, 8192]
    modes = {
        "fp32-highest": (jnp.float32,  jax.lax.Precision.HIGHEST, "fp32"),
        "fp32-default": (jnp.float32,  jax.lax.Precision.DEFAULT, "fp32"),
        "bf16":         (jnp.bfloat16, jax.lax.Precision.DEFAULT, "bf16"),
    }

    @functools.partial(jax.jit, static_argnames="precision")
    def matmul(x, y, precision):
        return jnp.matmul(x, y, precision=precision)

    rows = []
    for n in sizes:
        ka, kb = jax.random.split(jax.random.key(n))
        for mode, (dt, prec, peak_key) in modes.items():
            x = jax.random.normal(ka, (n, n), jnp.float32).astype(dt)
            y = jax.random.normal(kb, (n, n), jnp.float32).astype(dt)
            first, med, sd = time_call(functools.partial(matmul, precision=prec), x, y)
            tflops = 2 * n**3 / med / 1e12
            peak = peak_for(DEVICE_KIND, peak_key)
            pct = (100 * tflops / peak) if peak else np.nan
            rows.append(dict(**ENV, n=n, mode=mode, first_call_s=first, median_s=med, std_s=sd,
                             tflops=tflops, pct_peak=pct,
                             async_demo_ms=t_async * 1e3, sync_demo_ms=t_sync * 1e3))
            print(f"n={n:5d}  {mode:13s}  first={first*1e3:8.1f} ms  median={med*1e3:8.3f} ms  "
                  f"{tflops:7.2f} TFLOPS  {pct:5.1f}% of peak")
            del x, y

    # Question 3: numerical difference between the three modes (vs a float64 NumPy reference)
    n_chk = 256 if QUICK else 1024
    ka, kb = jax.random.split(jax.random.key(n_chk))
    x32 = jax.random.normal(ka, (n_chk, n_chk), jnp.float32)
    y32 = jax.random.normal(kb, (n_chk, n_chk), jnp.float32)
    ref = np.asarray(x32, np.float64) @ np.asarray(y32, np.float64)
    print(f"\nNumerical error vs float64 reference (n={n_chk}):")
    for mode, (dt, prec, _) in modes.items():
        o = np.asarray(matmul(x32.astype(dt), y32.astype(dt), precision=prec), np.float64)
        rel = np.abs(o - ref).max() / np.abs(ref).max()
        print(f"  {mode:13s} max relative error = {rel:.3e}")
        for r in rows:
            if r["mode"] == mode:
                r[f"max_rel_err_n{n_chk}"] = rel

    append_csv(rows, MATMUL_CSV)
    print(f"\nSaved {MATMUL_CSV}\n")


# --------------------------------------------------------------------------
# Part 2. CNN training (CIFAR-10, Flax NNX)
# --------------------------------------------------------------------------
def load_cifar10(n_train=None):
    try:
        import keras
        (xtr, ytr), (xte, yte) = keras.datasets.cifar10.load_data()
        src = "cifar10"
    except Exception as e:
        print("CIFAR-10 unavailable, using synthetic data:", type(e).__name__, e)
        rng = np.random.default_rng(0)
        xtr = rng.integers(0, 256, (50000, 32, 32, 3), dtype=np.uint8); ytr = rng.integers(0, 10, (50000, 1))
        xte = rng.integers(0, 256, (10000, 32, 32, 3), dtype=np.uint8); yte = rng.integers(0, 10, (10000, 1))
        src = "synthetic"
    ytr, yte = ytr.reshape(-1).astype(np.int32), yte.reshape(-1).astype(np.int32)
    if n_train:
        xtr, ytr, xte, yte = xtr[:n_train], ytr[:n_train], xte[:n_train // 4], yte[:n_train // 4]
    return xtr, ytr, xte, yte, src


def pool2(x):                                    # 2x2 max-pool, NHWC
    b, h, w, c = x.shape
    return x.reshape(b, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


_NNX_BASE = nnx.Module if _FLAX_OK else object   # avoid touching nnx at import when Flax is unavailable


class CNN(_NNX_BASE):
    def __init__(self, *, dtype, rngs):
        kw = dict(dtype=dtype, param_dtype=jnp.float32, rngs=rngs)   # bf16 compute, fp32 master weights
        self.c1 = nnx.Conv(3, 32, (3, 3), **kw)
        self.c2 = nnx.Conv(32, 64, (3, 3), **kw)
        self.c3 = nnx.Conv(64, 128, (3, 3), **kw)
        self.f1 = nnx.Linear(4 * 4 * 128, 256, **kw)
        self.f2 = nnx.Linear(256, 10, **kw)
        self.dtype = dtype

    def __call__(self, x):
        x = x.astype(self.dtype)
        x = pool2(nnx.relu(self.c1(x)))
        x = pool2(nnx.relu(self.c2(x)))
        x = pool2(nnx.relu(self.c3(x)))
        x = nnx.relu(self.f1(x.reshape(x.shape[0], -1)))
        return self.f2(x).astype(jnp.float32)


def make_trainer(dtype, lr=1e-3):
    model = CNN(dtype=dtype, rngs=nnx.Rngs(0))
    graphdef, params = nnx.split(model)
    tx = optax.adam(lr)

    def loss_fn(params, xb, yb):
        logits = nnx.merge(graphdef, params)(xb)
        return optax.softmax_cross_entropy_with_integer_labels(logits, yb).mean()

    @jax.jit
    def train_step(params, opt_state, x_all, y_all, idx):
        xb = x_all[idx].astype(jnp.float32) / 255.0      # batch gathered on the device
        yb = y_all[idx]
        loss, grads = jax.value_and_grad(loss_fn)(params, xb, yb)
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def accuracy(params, x, y):
        logits = nnx.merge(graphdef, params)(x.astype(jnp.float32) / 255.0)
        return (logits.argmax(-1) == y).mean()

    return params, tx.init(params), train_step, accuracy


def part2():
    print("=" * 78)
    print("PART 2 - CNN TRAINING (CIFAR-10, Flax NNX)")
    print("=" * 78)
    if not _FLAX_OK:
        print("Skipping Part 2: Flax/Optax could not be imported in this runtime.")
        return
    xtr, ytr, xte, yte, data_src = load_cifar10(n_train=2048 if QUICK else None)
    print(data_src, xtr.shape, xte.shape)
    # Whole dataset lives on the accelerator, so the CPU input pipeline is excluded from timing.
    x_train, y_train = jax.device_put(xtr), jax.device_put(ytr)
    x_test, y_test = jax.device_put(xte), jax.device_put(yte)

    cu_env = os.environ.get("CU_PER_HOUR")
    cu_per_hour = float(cu_env) if cu_env else None
    usd_per_cu = 0.10                    # Colab pay-as-you-go list price; verify in the report

    epochs = 2 if QUICK else 5
    batch_sizes = [128] if QUICK else [128, 512]
    dtypes = {"fp32": jnp.float32, "bf16": jnp.bfloat16}

    rows = []
    n = x_train.shape[0]
    for dname, dt in dtypes.items():
        for bs in batch_sizes:
            params, opt_state, train_step, accuracy = make_trainer(dt)
            steps = n // bs
            rng = np.random.default_rng(0)
            epoch_times, compile_s = [], None
            for ep in range(epochs):
                perm = rng.permutation(n)[: steps * bs].reshape(steps, bs)
                t0 = time.perf_counter()
                for s in range(steps):
                    if ep == 0 and s == 0:
                        tc = time.perf_counter()
                        params, opt_state, loss = train_step(params, opt_state, x_train, y_train, perm[s])
                        jax.block_until_ready(loss); compile_s = time.perf_counter() - tc
                    else:
                        params, opt_state, loss = train_step(params, opt_state, x_train, y_train, perm[s])
                jax.block_until_ready(loss)
                epoch_times.append(time.perf_counter() - t0)
            steady = epoch_times[1:] if len(epoch_times) > 1 else epoch_times   # drop epoch 0 (compile)
            ep_s = float(np.median(steady))
            acc = float(accuracy(params, x_test, y_test))
            cost = (ep_s / 3600) * cu_per_hour * usd_per_cu if cu_per_hour else np.nan
            rows.append(dict(**ENV, data=data_src, dtype=dname, batch=bs, epochs=epochs,
                             compile_s=compile_s, epoch_s=ep_s, step_ms=1e3 * ep_s / steps,
                             img_per_s=steps * bs / ep_s, test_acc=acc, final_loss=float(loss),
                             cu_per_hour=cu_per_hour if cu_per_hour else np.nan,
                             usd_per_epoch=cost, all_epoch_s=";".join(f"{t:.3f}" for t in epoch_times)))
            r = rows[-1]
            print(f"{dname} bs={bs:4d}  compile={compile_s:6.1f}s  epoch={ep_s:7.2f}s  "
                  f"step={r['step_ms']:7.2f} ms  {r['img_per_s']:9.0f} img/s  acc={acc:.3f}")

    append_csv(rows, CNN_CSV)
    print(f"\nSaved {CNN_CSV}\n")
    del x_train, y_train, x_test, y_test


# --------------------------------------------------------------------------
# Part 3. Gemma 3 1B LoRA fine-tuning (KerasHub, JAX backend)
# --------------------------------------------------------------------------
GEMMA_PROMPTS = [
    "What should I do on a trip to Europe?",
    "Explain the process of photosynthesis in a way that a child could understand.",
    "Write a short email to my professor asking for an extension on a homework.",
]
TEMPLATE = "Instruction:\n{instruction}\n\nResponse:\n{response}"


def _kaggle_creds():
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return
    try:
        from google.colab import userdata
        os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
        os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
    except Exception as e:
        raise RuntimeError(
            "Kaggle credentials not found. Add KAGGLE_USERNAME and KAGGLE_KEY in Colab Secrets "
            "(and allow notebook access), then use %run, not !python.") from e


def part3():
    print("=" * 78)
    print("PART 3 - GEMMA 3 1B LoRA FINE-TUNING (KerasHub)")
    print("=" * 78)
    # NOTE: do NOT pip-install keras/keras-hub here. Colab's default versions clash
    # (get_keras_mask / in_grain_data_pipeline import errors). Install a matched pair
    # in a separate cell BEFORE running this, then restart the runtime:
    #     !pip uninstall -y keras-nlp
    #     !pip install -q keras==3.15.1 keras-hub==0.26.0
    # (JAX is left untouched.)
    _kaggle_creds()

    try:
        import keras
        import keras_hub
    except ImportError as e:
        raise RuntimeError(
            "Keras/KerasHub import failed (" + str(e) + "). In a separate cell run:\n"
            "    !pip uninstall -y keras-nlp\n"
            "    !pip install -q keras==3.15.1 keras-hub==0.26.0\n"
            "then Runtime -> Restart session, then re-run this.") from e
    print("keras", keras.__version__, "| keras_hub", keras_hub.__version__,
          "| backend", keras.backend.backend())

    seq_len = int(os.environ.get("GEMMA_SEQ_LEN", "256"))
    batch = int(os.environ.get("GEMMA_BATCH", "1"))
    n_examples = int(os.environ.get("GEMMA_N_EXAMPLES", "100" if QUICK else "1000"))
    epochs = int(os.environ.get("GEMMA_EPOCHS", "1"))

    # Dataset used by the tutorial: databricks-dolly-15k, responses without context
    path = "databricks-dolly-15k.jsonl"
    if not os.path.exists(path):
        subprocess.run(["wget", "-q", "-O", path,
                        "https://huggingface.co/datasets/databricks/databricks-dolly-15k/"
                        "resolve/main/databricks-dolly-15k.jsonl"], check=True)
    prompts_list, responses_list = [], []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            if ex["context"]:
                continue
            prompts_list.append(ex["instruction"])
            responses_list.append(ex["response"])
    prompts_list = prompts_list[:n_examples]
    responses_list = responses_list[:n_examples]
    n_train = len(prompts_list)
    # Gemma 3's preprocessor expects a dict of prompts/responses, not pre-joined strings.
    data = {"prompts": prompts_list, "responses": responses_list}
    print(f"training examples: {n_train}  seq_len={seq_len}  batch={batch}  epochs={epochs}")

    t0 = time.perf_counter()
    gemma_lm = keras_hub.models.Gemma3CausalLM.from_preset("gemma3_instruct_1b")
    load_s = time.perf_counter() - t0
    print(f"model loaded in {load_s:.1f}s")

    sampler = keras_hub.samplers.TopKSampler(k=5, seed=2)
    gemma_lm.compile(sampler=sampler)

    def generate_all(tag):
        outs = []
        for p in GEMMA_PROMPTS:
            prompt = TEMPLATE.format(instruction=p, response="")
            t = time.perf_counter()
            text = gemma_lm.generate(prompt, max_length=256)
            dt = time.perf_counter() - t
            outs.append(dict(prompt=p, output=text, gen_s=dt))
            print(f"\n--- [{tag}] ({dt:.1f}s) ---\n{text}")
        return outs

    before = generate_all("BEFORE fine-tuning")

    # LoRA rank 4, AdamW, as in the tutorial
    gemma_lm.backbone.enable_lora(rank=4)
    gemma_lm.preprocessor.sequence_length = seq_len
    gemma_lm.summary()
    optimizer = keras.optimizers.AdamW(learning_rate=5e-5, weight_decay=0.01)
    optimizer.exclude_from_weight_decay(var_names=["bias", "scale"])
    gemma_lm.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=optimizer,
        weighted_metrics=[keras.metrics.SparseCategoricalAccuracy()],
        sampler=sampler,
    )

    class Timer(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.epoch_s, self.step_s = [], []
        def on_epoch_begin(self, epoch, logs=None):
            self.e0 = time.perf_counter()
        def on_train_batch_begin(self, batch, logs=None):
            self.b0 = time.perf_counter()
        def on_train_batch_end(self, batch, logs=None):
            self.step_s.append(time.perf_counter() - self.b0)
        def on_epoch_end(self, epoch, logs=None):
            self.epoch_s.append(time.perf_counter() - self.e0)

    timer = Timer()
    hist = gemma_lm.fit(data, epochs=epochs, batch_size=batch, callbacks=[timer])

    steps = np.array(timer.step_s)
    first_step = float(steps[0])
    steady_step = float(np.median(steps[1:])) if len(steps) > 1 else first_step
    steps_per_epoch = int(np.ceil(n_train / batch))
    res = dict(
        **ENV, keras=keras.__version__, keras_hub=keras_hub.__version__,
        preset="gemma3_instruct_1b", lora_rank=4, seq_len=seq_len, batch=batch,
        n_examples=n_train, epochs=epochs, model_load_s=load_s,
        epoch_s_wallclock=timer.epoch_s,
        first_step_s_incl_compile=first_step,
        steady_step_ms_median=steady_step * 1e3,
        steady_epoch_s_estimate=steady_step * steps_per_epoch,
        tokens_per_s_steady=batch * seq_len / steady_step,
        final_loss=float(hist.history["loss"][-1]),
        final_acc=float(hist.history.get("sparse_categorical_accuracy", [np.nan])[-1]),
        peak_mem_gb=device_peak_mem_gb(),
    )
    print("\nTiming summary:")
    for k in ("epoch_s_wallclock", "first_step_s_incl_compile", "steady_step_ms_median",
              "steady_epoch_s_estimate", "tokens_per_s_steady", "peak_mem_gb", "final_loss"):
        print(f"  {k:>28}: {res[k]}")

    after = generate_all("AFTER fine-tuning")
    res["samples_before"] = before
    res["samples_after"] = after
    with open(GEMMA_JSON, "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(f"\nSaved {GEMMA_JSON}\n")


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
def _run(name, fn):
    try:
        fn()
    except Exception:
        # Keep going so one failure does not lose the other parts. The traceback is in the log
        # and goes into the report's "Problems encountered" section.
        print(f"\n!!! {name} FAILED:\n{traceback.format_exc()}")


if __name__ == "__main__" or "get_ipython" in globals():
    if "1" in PARTS:
        _run("Part 1", part1)
    if "2" in PARTS:
        _run("Part 2", part2)
    if "3" in PARTS:
        _run("Part 3", part3)

    print(f"Log written to {LOG_PATH}")
    sys.stdout.flush()
    try:
        from google.colab import files
        for p in (MATMUL_CSV, CNN_CSV, GEMMA_JSON, LOG_PATH):
            if os.path.exists(p):
                files.download(p)
    except ImportError:
        print("Not on Colab; result files are in", os.getcwd())
