# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo==0.26.1", "numpy>=1.26,<3", "pandas>=2,<4", "altair>=5,<7"]
# ///
"""Public, deterministic, synthetic benchmark. No ISKRA project internals or secrets.

Optional GPU path uses PyTorch only if already installed and CUDA available.
No model download, external API, credential access, or background benchmark.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="ISKRA GLOBAL – Reproducible AI Reasoning and GPU Benchmark",
)


@app.cell
def _():
    import marimo as mo
    import altair as alt
    import csv
    import io
    import itertools
    import math
    import os
    import platform
    import re
    import statistics
    import time
    import numpy as np
    import pandas as pd

    return (
        alt,
        csv,
        io,
        itertools,
        math,
        mo,
        np,
        os,
        pd,
        platform,
        re,
        statistics,
        time,
    )


@app.cell
def _(mo):
    mo.md("""
    # ISKRA GLOBAL – Reproducible AI Reasoning and GPU Benchmark

    **INTELLIGENCE WITHOUT BORDERS · PRIVACY BY DESIGN**

    An independent, public research demonstrator for reproducible reasoning, error overlap
    and actual local CPU/GPU measurements. Every built-in task and matrix is synthetic.
    No customer documents, proprietary architecture, credentials, wallets, or private code
    are part of this notebook.

    **What is measured:** deterministic algorithms (not LLMs), optionally supplied
    model answers with the same task IDs, and a bounded matrix multiplication run on
    the resources actually allocated to this session. Missing GPUs or model results are
    reported as unavailable; they are never replaced with estimated results.

    Built-in examples are published and therefore are not a blind benchmark. For model
    research, prepare an additional unseen task set using the same methodology. Use
    independent test cases, matched prompts, precision, seeds, token limits and device.
    """)


@app.cell
def _(itertools):
    def subset_count_exact(values, target):
        # Exhaustive reference; positions are independent, including equal-valued positions.
        return sum(
            sum(combo) == target
            for n in range(len(values) + 1)
            for combo in itertools.combinations(values, n)
        )

    def subset_count_dp(values, target):
        # An independently structured exact calculation, also handles negative values.
        counts = {0: 1}
        for v in values:
            nxt = counts.copy()
            for s, n in counts.items():
                nxt[s + v] = nxt.get(s + v, 0) + n
            counts = nxt
        return counts.get(target, 0)

    def subset_greedy(values, target):
        # Intentionally restricted heuristic: finds at most one subset, not the full count.
        if target == 0:
            return 1
        remain = target
        for v in sorted(values, reverse=True):
            if 0 < v <= remain:
                remain -= v
        return int(remain == 0)

    def windows_exact(values, limit):
        return sum(
            sum(values[i:j]) <= limit
            for i in range(len(values))
            for j in range(i + 1, len(values) + 1)
        )

    def windows_prefix(values, limit):
        prefix = [0]
        for x in values:
            prefix.append(prefix[-1] + x)
        return sum(
            prefix[j] - prefix[i] <= limit
            for i in range(len(values))
            for j in range(i + 1, len(values) + 1)
        )

    def windows_shortcut(values, limit):
        # Sliding-window shortcut assumes all inputs nonnegative; negative inputs violate it.
        left = total = count = 0
        for right, value in enumerate(values):
            total += value
            while left <= right and total > limit:
                total -= values[left]
                left += 1
            count += right - left + 1
        return count

    def edit_exact(a, b):
        row = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            nxt = [i]
            for j, cb in enumerate(b, 1):
                nxt.append(min(row[j] + 1, nxt[-1] + 1, row[j - 1] + (ca != cb)))
            row = nxt
        return row[-1]

    def edit_positional(a, b):
        # Restricted edit estimate; not a generally optimal alignment.
        return abs(len(a) - len(b)) + sum(x != y for x, y in zip(a, b))

    def make_tasks():
        out = []
        subset_cases = [
            ([1, 2, 3, 4], 5), ([2, 2, 3, 5], 5),
            ([1, 1, 1, 1], 2), ([3, -1, 4, 2], 3),
        ]
        for i, (values, target) in enumerate(subset_cases, 1):
            oracle = subset_count_exact(values, target)
            if subset_count_dp(values, target) != oracle:
                raise RuntimeError("Independent subset oracle mismatch")
            out.append(dict(task_id=f"S{i:02}", family="Subset counting",
                            prompt=f"Count index-distinct subsets of {values} summing exactly to {target}. The empty subset is allowed. Return one integer.",
                            expected=oracle, exact=subset_count_dp(values, target),
                            shortcut=subset_greedy(values, target)))
        window_cases = [
            ([2, 1, 3, 1], 3), ([4, -3, 2, -1], 2),
            ([1, 1, 1, 1], 2), ([3, -4, 5, -2, 1], 3),
        ]
        for i, (values, limit) in enumerate(window_cases, 1):
            oracle = windows_exact(values, limit)
            if windows_prefix(values, limit) != oracle:
                raise RuntimeError("Independent window oracle mismatch")
            out.append(dict(task_id=f"W{i:02}", family="Window counting",
                            prompt=f"Count all nonempty contiguous subarrays of {values} whose sum is <= {limit}. Return one integer.",
                            expected=oracle, exact=windows_prefix(values, limit),
                            shortcut=windows_shortcut(values, limit)))
        edit_cases = [
            ("spare", "spear", 2), ("abc", "zabc", 1),
            ("plane", "plans", 1), ("abcd", "bcda", 2),
        ]
        for i, (a, b, oracle) in enumerate(edit_cases, 1):
            actual = edit_exact(a, b)
            if actual != oracle:
                raise RuntimeError("Known edit oracle mismatch")
            out.append(dict(task_id=f"E{i:02}", family="Edit distance",
                            prompt=f"Levenshtein distance from {a!r} to {b!r}; insertion, deletion and substitution cost one each; no transposition. Return one integer.",
                            expected=oracle, exact=actual, shortcut=edit_positional(a, b)))
        return out

    return (make_tasks,)


@app.cell
def _(make_tasks, mo, pd):
    tasks = pd.DataFrame(make_tasks())
    mo.vstack([
        mo.md("## 1 · Public synthetic tasks\n\n12 tasks in three families, each with a deterministic integer answer. The exact algorithms and deliberately restricted shortcuts are **not language models**. Their purpose is to validate the scoring pipeline and demonstrate distinct failure patterns."),
        mo.ui.table(tasks[["task_id", "family", "prompt", "expected"]], page_size=6),
        mo.download(tasks[["task_id", "family", "prompt"]].to_csv(index=False).encode("utf-8"),
                    filename="public_tasks.csv", label="Download task prompts (no answer column)"),
    ])
    return (tasks,)


@app.cell
def _(mo):
    answer_upload = mo.ui.file(filetypes=[".csv"], multiple=False, max_size=1_000_000,
                               label="Optional CSV: public synthetic model outputs only")
    mo.vstack([
        mo.md(
            """
            ## 2 · Evaluate externally obtained synthetic answers

            Obtain an answer from each model under identical conditions independently, then supply
            a small CSV with these exact headers: `model,task_id,answer`. An optional
            `latency_ms` column is accepted as user-supplied metadata; it is **not independently
            measured** by this notebook. Each `model,task_id` pair must occur once.
            Values in the answer column must be an integer to count as correct.

            Example schema (the following is only a format example, not measured model data):

            ```csv
            model,task_id,answer,latency_ms
            example-model,S01,0,500
            ```

            Share **only public synthetic answers**, never include private prompts, credentials,
            customer data or secrets. A hosted notebook may transmit this uploaded CSV to its
            own session environment. There is no third-party API call in this code.
            No supplied answers are executed as code.
            """
        ),
        answer_upload,
    ])
    return (answer_upload,)


@app.cell
def _(csv, io, math, pd, re):
    def score_answers(tasks, raw_csv=None):
        expected = tasks.set_index("task_id")["expected"].to_dict()
        family = tasks.set_index("task_id")["family"].to_dict()
        rows = []
        labels = {"Exact deterministic algorithm", "Restricted shortcut (not LLM)"}
        for task in tasks.to_dict("records"):
            for name, field in (("Exact deterministic algorithm", "exact"),
                                ("Restricted shortcut (not LLM)", "shortcut")):
                rows.append(dict(model=name, source="Built-in algorithm (not LLM)",
                                 task_id=task["task_id"], family=task["family"],
                                 answer=str(task[field]), expected=int(task["expected"]),
                                 correct=bool(task[field] == task["expected"]),
                                 latency_ms=None, parse_ok=True))
        if raw_csv is not None:
            if len(raw_csv) > 1_000_000:
                raise ValueError("CSV exceeds 1 MB.")
            reader = csv.DictReader(io.StringIO(raw_csv.decode("utf-8-sig"), newline=""))
            headers = reader.fieldnames or []
            required = {"model", "task_id", "answer"}
            if not (required <= set(headers) <= required | {"latency_ms"}) or len(headers) != len(set(headers)):
                raise ValueError("Unexpected or duplicate CSV headers.")
            seen = set()
            for i, record in enumerate(reader, 1):
                if i > 1200:
                    raise ValueError("CSV exceeds 1200 rows.")
                if None in record or any(v is None for v in record.values()):
                    raise ValueError("CSV has malformed row length.")
                model = record["model"].strip()
                task_id = record["task_id"].strip()
                answer = record["answer"].strip()
                if not re.fullmatch(r"[A-Za-z0-9._:/ +\-]{1,60}", model) or model in labels:
                    raise ValueError("Invalid or reserved model label.")
                if task_id not in expected or (model, task_id) in seen:
                    raise ValueError("Unknown task ID or duplicate model-task pair.")
                seen.add((model, task_id))
                if len(answer) > 100:
                    raise ValueError("Answer text is too long.")
                parse_ok = bool(re.fullmatch(r"-?\d{1,15}", answer))
                latency = record.get("latency_ms", "").strip()
                if latency:
                    try:
                        latency = float(latency)
                    except ValueError as exc:
                        raise ValueError("Invalid latency value.") from exc
                    if not math.isfinite(latency) or not 0 <= latency <= 1e9:
                        raise ValueError("Latency must be finite and nonnegative.")
                else:
                    latency = None
                rows.append(dict(model=model, source="CSV supplied (attribution unverified)",
                                 task_id=task_id, family=family[task_id], answer=answer,
                                 expected=int(expected[task_id]),
                                 correct=bool(parse_ok and int(answer) == expected[task_id]),
                                 latency_ms=latency, parse_ok=parse_ok))
        return pd.DataFrame(rows)

    def summarize_scores(scores, task_count):
        result = scores.groupby(["model", "source"], as_index=False).agg(
            answered=("task_id", "count"), correct=("correct", "sum"),
            integer_answers=("parse_ok", "sum"))
        result["accuracy_pct_answered"] = 100 * result["correct"] / result["answered"]
        result["coverage_pct"] = 100 * result["answered"] / task_count
        result["accuracy_pct_all_tasks"] = 100 * result["correct"] / task_count
        return result

    def error_correlations(scores):
        rows = []
        wide = scores.pivot(index="task_id", columns="model", values="correct")
        names = list(wide.columns)
        for a in names:
            for b in names:
                pair = wide[[a, b]].dropna()
                if a == b:
                    left = 1 - wide[a].dropna().astype(int)
                    right = left
                else:
                    left = 1 - pair.iloc[:, 0].astype(int)
                    right = 1 - pair.iloc[:, 1].astype(int)
                n = len(left)
                constant = left.nunique() < 2 or right.nunique() < 2
                corr = float(left.corr(right)) if n >= 3 and not constant else None
                if corr is not None and not math.isfinite(corr):
                    corr = None
                rows.append(dict(model_a=a, model_b=b, overlap=n, correlation=corr,
                                 both_wrong=int(((left == 1) & (right == 1)).sum()),
                                 label="n/a" if corr is None else f"{corr:.2f}"))
        return pd.DataFrame(rows)

    return error_correlations, score_answers, summarize_scores


@app.cell
def _(answer_upload, mo, score_answers, tasks):
    _input = None
    if answer_upload.value:
        _input = answer_upload.value[0].contents
    try:
        scores = score_answers(tasks, _input)
        score_notice = mo.md("Scoring complete. Uploaded model attribution, execution and latency are not independently verified." if _input is not None else "No model-answer CSV loaded. Only deterministic algorithm baselines are shown.")
    except (ValueError, UnicodeError) as _exc:
        scores = score_answers(tasks)
        score_notice = mo.callout(mo.md(f"CSV rejected: {_exc}"), kind="warn")
    score_notice
    return (scores,)


@app.cell
def _(alt, mo, scores, summarize_scores, tasks):
    quality = summarize_scores(scores, len(tasks))
    quality_chart = alt.Chart(quality).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("accuracy_pct_answered:Q", title="Correct among submitted answers (%)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("model:N", title=None, sort="-x"),
        color=alt.Color("source:N", title="Data provenance"),
        tooltip=["model:N", "source:N", "answered:Q", "correct:Q",
                 alt.Tooltip("accuracy_pct_answered:Q", format=".1f"),
                 alt.Tooltip("coverage_pct:Q", format=".1f"),
                 alt.Tooltip("accuracy_pct_all_tasks:Q", format=".1f")],
    ).properties(title="Accuracy and coverage are separate", height=max(100, 36 * len(quality)))
    mo.vstack([
        mo.md("### Accuracy / coverage\nA model can score 100% among a partial submission without completing the benchmark. Always inspect coverage, number correct, and provenance."),
        mo.ui.altair_chart(quality_chart, chart_selection=False),
        mo.ui.table(quality, page_size=8),
        mo.ui.table(scores[["model", "source", "task_id", "family", "answer", "expected", "correct", "parse_ok"]], page_size=10),
    ])


@app.cell
def _(alt, error_correlations, mo, scores):
    corr = error_correlations(scores)
    corr_plot = alt.Chart(corr).mark_rect(stroke="white", strokeWidth=1).encode(
        x=alt.X("model_a:N", title=None, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("model_b:N", title=None),
        color=alt.condition("isValid(datum.correlation)",
                            alt.Color("correlation:Q", scale=alt.Scale(domain=[-1, 1], scheme="redblue"), title="Pearson r"),
                            alt.value("#bcbcbc")),
        tooltip=["model_a:N", "model_b:N", "overlap:Q", "both_wrong:Q",
                 alt.Tooltip("correlation:Q", format=".3f"), "label:N"],
    ).properties(title="Error-pattern correlation (shared task IDs)", width=400, height=300)
    corr_text = alt.Chart(corr).mark_text(fontWeight="bold", color="#111").encode(
        x=alt.X("model_a:N"), y=alt.Y("model_b:N"), text="label:N")
    mo.vstack([
        mo.md("### Error overlap\nPearson correlation of binary error indicators, computed only on shared submitted task IDs. Undefined (n/a) for fewer than 3 overlaps or when either sequence is constant. Positive association may indicate common errors; correlation here is descriptive, not a significance claim. The sample is small."),
        mo.ui.altair_chart(corr_plot + corr_text, chart_selection=False),
        mo.ui.table(corr, page_size=8),
    ])


@app.cell
def _(mo):
    mo.md("""
    ## 3 · Actual CPU / optional allocated CUDA GPU

    A single bounded float32 matrix multiplication workload on matching synthetic inputs.
    CPU uses NumPy's installed BLAS; if requested and a CUDA-capable PyTorch runtime is
    already present, the same matrices are copied to CUDA device 0 once. Each device
    performs one warm-up followed by the chosen number of timed repetitions. GPU
    multiplication synchronizes before and after each timed call; transfer time is
    reported separately. Correctness is evaluated on 16 sampled entries against
    independent float64 dot products, tolerance `rtol=0.002, atol=0.002`.

    This measures this particular numerical kernel, **not LLM inference performance**.
    Library implementations and hardware clocks may differ; CPU/GPU speedups here are
    not an estimate of tokens/sec. The notebook never installs PyTorch, downloads
    model weights, calls a paid API or schedules a background job.
    """)


@app.cell
def _(mo):
    dims = mo.ui.dropdown(options=[128, 256, 512, 1024, 1536], value=512,
                          label="Square matrix dimension (n)")
    repeats = mo.ui.dropdown(options=[3, 5, 7], value=3, label="Timed repetitions")
    use_cuda = mo.ui.checkbox(value=True, label="Also test allocated CUDA GPU if available")
    start_benchmark = mo.ui.run_button(label="Run bounded benchmark now", kind="success")
    mo.vstack([mo.hstack([dims, repeats]), use_cuda, start_benchmark])
    return dims, repeats, start_benchmark, use_cuda


@app.cell
def _(np, os, platform, statistics, time):
    def compute_benchmark(n, repeats, want_cuda):
        if n not in (128, 256, 512, 1024, 1536) or repeats not in (3, 5, 7):
            raise ValueError("Benchmark settings outside allowed small range.")
        rng = np.random.default_rng(20261230)
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        indexes = [0, n // 3, (2 * n) // 3, n - 1]
        oracle = np.array([
            float(np.dot(a[i, :].astype(np.float64), b[:, j].astype(np.float64)))
            for i in indexes for j in indexes
        ], dtype=np.float64).reshape(4, 4)
        reports = []

        def result_row(name, backend, times, actual, h2d=None, d2h=None, vram=None):
            med = statistics.median(times)
            errors = np.abs(actual - oracle)
            ok = bool(np.isfinite(actual).all() and np.allclose(actual, oracle, rtol=0.002, atol=0.002))
            return dict(device=name, backend=backend, n=n, repeats=len(times),
                        median_ms=med * 1000, min_ms=min(times) * 1000,
                        max_ms=max(times) * 1000,
                        gflops=(2 * n ** 3) / (med * 1e9), checked_entries=16,
                        max_abs_error=float(np.max(errors)), correct=ok,
                        matrix_working_set_mib=(3 * n * n * 4) / 2**20,
                        physical_vram_gib=vram, host_to_device_ms=h2d,
                        device_to_host_ms=d2h,
                        times_ms=[round(x * 1000, 5) for x in times])

        cpu_out = np.empty((n, n), dtype=np.float32)
        np.matmul(a, b, out=cpu_out)
        cpu_times = []
        for _ in range(repeats):
            began = time.perf_counter()
            np.matmul(a, b, out=cpu_out)
            cpu_times.append(time.perf_counter() - began)
        reports.append(result_row("CPU", f"NumPy {np.__version__}", cpu_times,
                                  cpu_out[np.ix_(indexes, indexes)].astype(np.float64)))
        status = "CUDA not requested"
        if want_cuda:
            try:
                import torch
            except ImportError:
                status = "CUDA not tested: PyTorch is not installed."
            else:
                if not torch.cuda.is_available():
                    status = f"CUDA unavailable to PyTorch {torch.__version__}."
                else:
                    try:
                        device = torch.device("cuda:0")
                        properties = torch.cuda.get_device_properties(device)
                        name = f"CUDA 0: {properties.name}"
                        torch.cuda.synchronize(device)
                        began = time.perf_counter()
                        ga = torch.from_numpy(a).to(device)
                        gb = torch.from_numpy(b).to(device)
                        torch.cuda.synchronize(device)
                        h2d = (time.perf_counter() - began) * 1000
                        gc = torch.empty((n, n), dtype=torch.float32, device=device)
                        # Avoid TF32 differences for this float32 experiment; restore user setting.
                        precision = torch.backends.cuda.matmul.allow_tf32
                        try:
                            torch.backends.cuda.matmul.allow_tf32 = False
                            with torch.no_grad():
                                torch.mm(ga, gb, out=gc)
                                torch.cuda.synchronize(device)
                                gpu_times = []
                                for _ in range(repeats):
                                    torch.cuda.synchronize(device)
                                    began = time.perf_counter()
                                    torch.mm(ga, gb, out=gc)
                                    torch.cuda.synchronize(device)
                                    gpu_times.append(time.perf_counter() - began)
                            began = time.perf_counter()
                            host_result = gc.detach().cpu().numpy()
                            torch.cuda.synchronize(device)
                            d2h = (time.perf_counter() - began) * 1000
                            actual = host_result[np.ix_(indexes, indexes)].astype(np.float64)
                            reports.append(result_row(
                                name, f"PyTorch {torch.__version__}", gpu_times, actual, h2d, d2h,
                                properties.total_memory / 2**30))
                            status = f"Measured CUDA device 0; visible CUDA devices: {torch.cuda.device_count()}."
                        finally:
                            torch.backends.cuda.matmul.allow_tf32 = precision
                    except Exception as exc:
                        # No fake GPU row; avoid including sensitive paths in exception strings.
                        status = f"GPU test could not complete ({type(exc).__name__}); no measurement inferred."
        try:
            logical = len(os.sched_getaffinity(0))
        except AttributeError:
            logical = os.cpu_count()
        return dict(rows=reports, gpu_status=status,
                    system={"python": platform.python_version(), "machine": platform.machine(),
                            "cpu_logical_affinity": logical,
                            "inputs_seed": 20261230, "dtype": "float32",
                            "warmups_per_device": 1})

    return (compute_benchmark,)


@app.cell
def _(compute_benchmark, dims, mo, repeats, start_benchmark, use_cuda):
    benchmark_result = None
    if start_benchmark.value:
        benchmark_result = compute_benchmark(int(dims.value), int(repeats.value), bool(use_cuda.value))
    mo.md("Benchmark has not run. Select settings and click **Run bounded benchmark now**." if benchmark_result is None else "Measured device results follow.")
    return (benchmark_result,)


@app.cell
def _(alt, benchmark_result, mo, pd):
    if benchmark_result is None:
        _benchmark_view = mo.md("No numerical runtime results yet; no synthetic timing estimates are shown.")
    else:
        _bench_table = pd.DataFrame(benchmark_result["rows"])
        _chart = alt.Chart(_bench_table).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("median_ms:Q", title="Median measured kernel time (ms)"),
            y=alt.Y("device:N", title=None),
            color=alt.Color("correct:N", title="Sampled correctness"),
            tooltip=["device:N", "backend:N", "n:Q", "repeats:Q",
                     alt.Tooltip("median_ms:Q", format=".3f"),
                     alt.Tooltip("gflops:Q", format=".2f"),
                     alt.Tooltip("max_abs_error:Q", format=".5f"), "correct:N"],
        ).properties(title="Actual measurements — lower is better", height=100)
        _benchmark_view = mo.vstack([
            mo.md(benchmark_result["gpu_status"]),
            mo.md(f"Python {benchmark_result['system']['python']}, available logical CPU affinity: {benchmark_result['system']['cpu_logical_affinity']}. Working set counts A, B and C only; actual process and GPU memory use can be larger."),
            mo.ui.altair_chart(_chart, chart_selection=False),
            mo.ui.table(_bench_table, page_size=5),
            mo.download(_bench_table.to_csv(index=False).encode("utf-8"),
                        filename="measured_compute.csv", label="Download measured results"),
        ])
    _benchmark_view


@app.cell
def _(alt, mo, pd):
    capacity = pd.DataFrame([
        {"parameters_B": p, "precision_bits": bits, "weights_only_GB": p * bits / 8,
         "status": "Analytical lower bound; not a measurement"}
        for p in (7, 14, 32) for bits in (4, 8, 16)
    ])
    capacity_chart = alt.Chart(capacity).mark_bar().encode(
        x=alt.X("parameters_B:O", title="Model parameters (billions)"),
        y=alt.Y("weights_only_GB:Q", title="Weights only (decimal GB)"),
        color=alt.Color("precision_bits:N", title="Bits per weight"),
        xOffset="precision_bits:N",
        tooltip=["parameters_B:O", "precision_bits:N", "weights_only_GB:Q", "status:N"],
    ).properties(title="Analytical model-weight storage floor — not observed usage")
    mo.vstack([
        mo.md(
            """
            ## 4 · Why request access to a high-memory GPU session (96 GB requested)

            The next experimental stage would compare independently selected 7B, 14B and
            32B open-weight models with the same task IDs, prompts, output limits, seed,
            precision, context, warm-up, measured throughput and actual peak VRAM.
            A high-memory session could reduce unloading/reloading and allow larger
            contexts or candidate model comparisons within one reproducible experiment.

            The chart is only an arithmetic lower bound: parameters × bits ÷ 8.
            Quantization metadata, memory fragmentation, KV cache, runtime buffers
            and input/output tensors add overhead. A requested 96 GB is not a guarantee
            of availability, sufficient free memory, or any LLM performance.
            This notebook does not load or download those models. No equivalence to
            Astra, GPT, Claude or another frontier model has been established.
            """
        ),
        mo.ui.altair_chart(capacity_chart, chart_selection=False),
        mo.ui.table(capacity, page_size=9),
        mo.md("All built-in data are fictional. No external service, persistence job or credential is needed. A user must explicitly run numerical measurement. Costs and provider quotas remain subject to the actual allocated session."),
    ])


if __name__ == "__main__":
    app.run()
