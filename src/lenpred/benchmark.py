"""Reproducible benchmark on databricks-dolly-15k.

Pipeline (seed=42):
1. download + tokenize dolly-15k (cl100k_base), split 10,000 / 2,000 / rest;
2. fit :class:`LengthPredictor` on train, pick alpha on val, report test metrics
   and single-request CPU latency;
3. estimate sustainable capacity (FCFS draining a saturated queue of all test
   prompts) and replay Poisson workloads drawn from the *test* split only:
   - load sweep over ``LOAD_FACTORS`` for all four policies;
   - heavy-overload burst (``BURST_LOAD`` x capacity, ``BURST_N`` requests),
     plus per-request TTFTs for the CDF;
   - aging ablation of ``lenpred_aged`` on the burst workload;
   - seed robustness of the burst headline over ``ROBUST_SEEDS``.
4. write ``results/benchmark_dolly15k.json`` and render the charts.

Every policy in a comparison sees the exact same arrival timestamps and prompts.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn

from lenpred import __version__
from lenpred.data import DOLLY_URL, download_dolly, load_dolly, sha256_file, split_records
from lenpred.predictor import DENSE_FEATURES, LengthPredictor
from lenpred.simulator import POLICIES, SimConfig, estimate_capacity_rps, poisson_arrivals, simulate

SEED = 42
LOAD_FACTORS = (0.7, 0.9, 1.1, 1.3, 1.5)
SWEEP_N = 1_500
BURST_LOAD = 1.4
BURST_N = 2_000
DEFAULT_AGING = 15.0  # helper default only; run() tunes the rate on the val split
AGING_SWEEP = (0.0, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 40.0, 100.0)
# Aging-rate selection rule, applied on a VALIDATION-split workload only:
# minimise p50 TTFT subject to p99 TTFT <= TAIL_BUDGET x FCFS p99 TTFT.
TAIL_BUDGET = 1.5
ROBUST_SEEDS = (0, 1, 2, 3, 4)
HEADLINE_KEYS = (
    "ttft_p50_s", "ttft_p90_s", "ttft_p95_s", "ttft_p99_s", "ttft_mean_s", "ttft_max_s",
    "e2e_p50_s", "e2e_p95_s", "e2e_p99_s", "short_ttft_p50_s", "long_ttft_p95_s",
    "max_wait_s", "throughput_tok_s", "makespan_s", "preemptions", "n", "n_short", "n_long",
)


def _workload(test, pred_test, n: int, rate_rps: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(test), size=n, replace=n > len(test))
    p = np.array([test[i].prompt_tokens for i in idx])
    o = np.array([test[i].output_tokens for i in idx])
    pr = pred_test[idx]
    arr = poisson_arrivals(n, rate_rps, seed=seed + 1)
    return p, o, pr, arr, idx


def _run(policy, wl, cfg, aging=DEFAULT_AGING):
    p, o, pr, arr, _ = wl
    res = simulate(p, o, pr, arr, policy, cfg, aging_tokens_per_sec=aging)
    bad = [k for k, v in res.invariants.items() if isinstance(v, bool) and not v]
    if bad:
        raise AssertionError(f"invariant(s) violated for {policy}: {bad}")
    return res


def _metrics(res) -> dict:
    return {k: res.metrics[k] for k in HEADLINE_KEYS} | {"invariants": res.invariants}


def run(out_dir: Path, data_dir: Path, seed: int = SEED, plot: bool = True) -> dict:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SimConfig()

    print("[1/5] dataset: databricks-dolly-15k")
    path = download_dolly(data_dir)
    records = load_dolly(data_dir)
    splits = split_records(records, seed=seed)
    print(f"      {len(records)} records -> train {len(splits.train)} / "
          f"val {len(splits.val)} / test {len(splits.test)}")

    print("[2/5] predictor: fit on train, alpha on val, evaluate on test")
    t0 = time.time()
    pred = LengthPredictor(max_tokens=cfg.max_output_tokens).fit(splits.train, splits.val)
    fit_s = time.time() - t0
    ev_test = pred.evaluate(splits.test).to_dict()
    ev_val = pred.evaluate(splits.val).to_dict()
    latency = pred.benchmark_latency_ms(splits.test, n=3_000)
    pred_test = pred.predict(splits.test)
    one = np.array([pred.predict_one(r.prompt, r.prompt_tokens) for r in splits.test[:500]])
    fast_path_max_abs_diff = float(np.max(np.abs(one - pred_test[:500])))
    true_out = np.array([r.output_tokens for r in splits.test])
    print(f"      alpha={pred.alpha_}  spearman={ev_test['spearman_rho']:.3f}  "
          f"latency p50={latency['p50_ms']:.3f}ms p95={latency['p95_ms']:.3f}ms")

    print("[3/5] capacity estimate (FCFS draining all test prompts)")
    cap = estimate_capacity_rps(
        [r.prompt_tokens for r in splits.test], true_out, cfg
    )
    print(f"      sustainable ~ {cap:.2f} req/s")

    print("[4/5] simulations")
    # 4a) tune the aging rate on the validation split (never on test)
    pred_val = pred.predict(splits.val)
    val_wl = _workload(splits.val, pred_val, BURST_N, BURST_LOAD * cap, seed + 7)
    fcfs_val_p99 = _run("fcfs", val_wl, cfg).metrics["ttft_p99_s"]
    tuning = {}
    for a in AGING_SWEEP:
        m = _run("lenpred_aged", val_wl, cfg, aging=a).metrics
        tuning[f"{a:g}"] = {"ttft_p50_s": m["ttft_p50_s"], "ttft_p99_s": m["ttft_p99_s"]}
    feasible = [a for a in AGING_SWEEP if tuning[f"{a:g}"]["ttft_p99_s"] <= TAIL_BUDGET * fcfs_val_p99]
    aging_rate = (
        min(feasible, key=lambda a: tuning[f"{a:g}"]["ttft_p50_s"]) if feasible else max(AGING_SWEEP)
    )
    print(f"      tuned aging on val: {aging_rate:g} tok/s "
          f"(rule: min p50 s.t. p99 <= {TAIL_BUDGET}x FCFS p99 = {fcfs_val_p99:.2f}s)")

    sweep = {}
    for lf in LOAD_FACTORS:
        wl = _workload(splits.test, pred_test, SWEEP_N, lf * cap, seed)
        sweep[f"{lf:.1f}"] = {pol: _metrics(_run(pol, wl, cfg, aging_rate)) for pol in POLICIES}
        print(f"      load {lf:.1f}x  p50 TTFT  " + "  ".join(
            f"{pol}={sweep[f'{lf:.1f}'][pol]['ttft_p50_s']:.2f}s" for pol in POLICIES))

    burst_wl = _workload(splits.test, pred_test, BURST_N, BURST_LOAD * cap, seed)
    burst_runs = {pol: _run(pol, burst_wl, cfg, aging_rate) for pol in POLICIES}
    burst = {pol: _metrics(r) for pol, r in burst_runs.items()}
    burst_ttft = {pol: np.round(r.ttft_s, 4).tolist() for pol, r in burst_runs.items()}

    aging = {}
    for a in AGING_SWEEP:
        aging[f"{a:g}"] = _metrics(_run("lenpred_aged", burst_wl, cfg, aging=a))
    print("      aging sweep (p50 / p99 TTFT): " + "  ".join(
        f"{k}:{v['ttft_p50_s']:.2f}/{v['ttft_p99_s']:.2f}" for k, v in aging.items()))

    robust = {pol: {"ttft_p50_s": [], "ttft_p99_s": [], "max_wait_s": []} for pol in POLICIES}
    for s in ROBUST_SEEDS:
        wl = _workload(splits.test, pred_test, BURST_N, BURST_LOAD * cap, 1000 + s)
        for pol in POLICIES:
            m = _run(pol, wl, cfg, aging_rate).metrics
            for k in robust[pol]:
                robust[pol][k].append(m[k])

    result = {
        "meta": {
            "lenpred_version": __version__,
            "seed": seed,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "runtime_s": None,
            "note": (
                "Simulator timings are a simplified replay model (see SimConfig), "
                "not measured GPU wall-clock. Predictor latency IS measured on this CPU."
            ),
        },
        "dataset": {
            "name": "databricks/databricks-dolly-15k",
            "license": "CC-BY-SA-3.0",
            "url": DOLLY_URL,
            "sha256": sha256_file(path),
            "n_records": len(records),
            "n_train": len(splits.train),
            "n_val": len(splits.val),
            "n_test": len(splits.test),
            "tokenizer": "tiktoken cl100k_base",
            "test_output_tokens": {
                "p50": float(np.percentile(true_out, 50)),
                "p90": float(np.percentile(true_out, 90)),
                "p99": float(np.percentile(true_out, 99)),
                "mean": float(true_out.mean()),
                "share_short_le_40": float(np.mean(true_out <= cfg.short_max_tokens)),
                "share_long_ge_150": float(np.mean(true_out >= cfg.long_min_tokens)),
            },
        },
        "predictor": {
            "model": "TF-IDF word(1,2) max_features=12000 sublinear_tf + standardized "
                     "structural features -> Ridge on log1p(output_tokens)",
            "dense_features": list(DENSE_FEATURES),
            "alpha": pred.alpha_,
            "val_mae_log_by_alpha": {f"{k:g}": v for k, v in pred.val_mae_log_by_alpha_.items()},
            "fit_seconds": fit_s,
            "val": ev_val,
            "test": ev_test,
            "latency_single_request_ms": latency,
            "fast_path_max_abs_diff_tokens": fast_path_max_abs_diff,
        },
        "simulator": {
            "config": cfg.to_dict(),
            "capacity_rps": cap,
            "capacity_method": "n_test / makespan of FCFS draining all test prompts arriving at t=0",
            "aging_tokens_per_sec": aging_rate,
        },
        "aging_tuning_val": {
            "split": "val",
            "rule": f"minimise p50 TTFT s.t. p99 TTFT <= {TAIL_BUDGET} x FCFS p99 TTFT",
            "load_factor": BURST_LOAD,
            "n_requests": BURST_N,
            "workload_seed": seed + 7,
            "fcfs_ttft_p99_s": fcfs_val_p99,
            "grid": tuning,
            "selected_aging_tokens_per_sec": aging_rate,
        },
        "load_sweep": {"n_requests": SWEEP_N, "load_factors": list(LOAD_FACTORS), "results": sweep},
        "overload_burst": {
            "n_requests": BURST_N,
            "load_factor": BURST_LOAD,
            "arrival_rate_rps": BURST_LOAD * cap,
            "results": burst,
            "ttft_per_request_s": burst_ttft,
        },
        "aging_sweep": {
            "load_factor": BURST_LOAD,
            "n_requests": BURST_N,
            "aging_tokens_per_sec": list(AGING_SWEEP),
            "results": aging,
            "reference": {pol: burst[pol] for pol in ("fcfs", "sjf_pred", "oracle_sjf")},
        },
        "seed_robustness": {
            "load_factor": BURST_LOAD,
            "n_requests": BURST_N,
            "workload_seeds": [1000 + s for s in ROBUST_SEEDS],
            "results": robust,
        },
    }
    result["meta"]["runtime_s"] = round(time.time() - t_start, 1)
    out = out_dir / "benchmark_dolly15k.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"[5/5] wrote {out}")
    if plot:
        from lenpred.plot import render_all

        for p in render_all(out, out_dir):
            print(f"      wrote {p}")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="lenpred benchmark on databricks-dolly-15k")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)
    run(args.out, args.data, seed=args.seed, plot=not args.no_plot)


if __name__ == "__main__":
    main()
