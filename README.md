# lenpred

![tests](https://img.shields.io/badge/tests-25%2F25-brightgreen?style=flat-square)
![CPU latency](https://img.shields.io/badge/CPU%20latency-0.012%20ms%20p50-blue?style=flat-square)
![dataset](https://img.shields.io/badge/dataset-databricks--dolly--15k-orange?style=flat-square)
![license](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)

Length-aware request scheduling for vLLM: a CPU output-length predictor, an aged shortest-job-first admission queue, and a continuous-batching replay simulator to compare policies.

Under overload, FCFS makes short requests wait behind long generations (head-of-line blocking). Pure predicted-SJF cuts p50 TTFT by about 100x but starves long generations at p99; aged predicted-SJF adds one parameter (tokens of priority gained per second of waiting) that moves between those two ends of the p50-vs-p99 frontier.

## Results at a glance

All numbers below come from `results/benchmark_dolly15k.json` (seed 42). Latencies in the simulator tables are model time, not GPU wall-clock; see [Limitations](#limitations-and-what-this-repo-is-not).

<img src="results/ttft_overload_comparison.png" width="880" alt="Median TTFT vs load, and TTFT tail breakdown at 1.4x overload">

### 1.4x overload, n=2,000

2,000 requests sampled from the held-out test split, Poisson arrivals at 38.05 req/s (1.4x the estimated capacity of 27.18 req/s). Every policy sees the same prompts and the same arrival timestamps. "Short" is a true output of 40 tokens or fewer (n=941); "long" is 150 tokens or more (n=248).

| Policy | TTFT p50 | TTFT p95 | TTFT p99 | Short p50 | Long p95 | Max wait | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| FCFS (vLLM default) | 9.015 s | 17.59 s | 18.99 s | 9.000 s | 17.51 s | 19.41 s | 1,960 tok/s |
| Predicted SJF (no aging) | 0.093 s | 38.45 s | 54.43 s | 0.062 s | 50.76 s | 60.34 s | 1,920 tok/s |
| Aged predicted SJF, 7.5 tok/s | 5.607 s | 18.75 s | 25.08 s | 3.224 s | 25.50 s | 52.21 s | 1,901 tok/s |
| Oracle SJF (true lengths) | 0.074 s | 10.74 s | 45.59 s | 0.045 s | 48.95 s | 58.40 s | 1,936 tok/s |

Reading the table:

- Predicted SJF lowers p50 TTFT from 9.015 s to 0.093 s (97x) and raises p99 from 18.99 s to 54.43 s (2.9x).
- Aging at 7.5 tok/s gives p50 5.607 s (38% below FCFS) with p99 25.08 s (1.32x FCFS, less than half of pure SJF).
- Aging at this rate barely moves the worst case: max wait is 52.21 s against 60.34 s for pure SJF and 19.41 s for FCFS. Higher rates fix that at the cost of p50 (see the sweep below).
- Throughput differs by at most 3% across policies. The policies reorder work; they do not create capacity.

The aging rate of 7.5 tok/s was not picked on this workload. It was selected on a separate validation-split workload (n=2,000, 1.4x load, seed 49) with the rule "minimise p50 TTFT subject to p99 TTFT <= 1.5x FCFS p99 TTFT".

<img src="results/predictor_and_cdf.png" width="880" alt="TTFT empirical CDF at 1.4x load, and the aging-rate p50 vs p99 trade-off">

### Aging sweep

Same n=2,000 burst workload, `lenpred_aged` policy, aging rate varied. The full grid in the JSON is 0, 1, 2, 3, 5, 7.5, 10, 15, 40, 100 tok/s.

| Aging rate | TTFT p50 | TTFT p95 | TTFT p99 | Max wait |
|---|---:|---:|---:|---:|
| 0 tok/s (pure SJF) | 0.093 s | 38.45 s | 54.43 s | 60.34 s |
| 3 tok/s | 0.262 s | 23.15 s | 35.10 s | 59.35 s |
| 7.5 tok/s (selected on val) | 5.607 s | 18.75 s | 25.08 s | 52.21 s |
| 40 tok/s | 8.601 s | 17.18 s | 18.89 s | 24.00 s |
| FCFS, for reference | 9.015 s | 17.59 s | 18.99 s | 19.41 s |

### Predictor

TF-IDF word 1-2 grams (12,000 features, sublinear TF) plus 15 standardized structural features, fed to a Ridge regression on `log1p(output_tokens)`. Trained on 10,000 records, `alpha=3.0` chosen on 2,000 validation records, evaluated on the remaining 3,011.

| Metric (test, n=3,011) | Value |
|---|---:|
| Spearman rho | 0.561 |
| Kendall tau | 0.396 |
| MAE | 49.0 tokens |
| Median AE | 21.7 tokens |
| Within 2x of true length | 57.9% |

| Single-request CPU latency (n=3,000 calls after 200 warmup) | Value |
|---|---:|
| p50 | 0.012 ms |
| p95 | 0.129 ms |
| p99 | 0.263 ms |
| max | 1.174 ms |

Latency is measured wall-clock on the machine that produced the JSON (Apple arm64, Python 3.13.13) and will differ on other hardware. The hot path `predict_one` is hand-rolled; it matched the batch scikit-learn path to within 4.5e-13 tokens on 500 test prompts.

A Spearman rho of 0.561 is a weak predictor. The gap between the "Predicted SJF" and "Oracle SJF" rows shows what that costs: p50 is close (0.093 s vs 0.074 s), p95 is not (38.45 s vs 10.74 s).

### Seed robustness

The 1.4x burst was repeated on 5 independent workloads (seeds 1000 to 1004, n=2,000 each), with the aging rate fixed at 7.5 tok/s.

| Policy | TTFT p50, min to max | TTFT p99, min to max |
|---|---:|---:|
| FCFS | 9.18 to 10.85 s | 16.60 to 21.71 s |
| Predicted SJF | 0.096 to 0.116 s | 53.48 to 57.85 s |
| Aged predicted SJF, 7.5 tok/s | 5.22 to 7.50 s | 25.05 to 27.24 s |
| Oracle SJF | 0.075 to 0.084 s | 40.97 to 46.18 s |

In all 5 seeds the ordering matches the headline run: aged p50 is below FCFS p50, and aged p99 is below pure-SJF p99. The FCFS-to-SJF p50 ratio ranges from 79x to 98x.

## Architecture and vLLM integration

```mermaid
flowchart LR
    A["Prompt"] --> B["LengthPredictor<br/>(TF-IDF + structural Ridge, 0.012 ms p50)"]
    B --> C["PriorityScorer<br/>(predicted tokens -> integer priority)"]
    B --> D["AgedAdmissionQueue<br/>(key = pred + rate * arrival)"]
    D --> C
    C --> E["vLLM<br/>--scheduling-policy priority"]
```

vLLM started with `--scheduling-policy priority` orders its waiting queue by `(priority, arrival_time)`, lower value first. `PriorityScorer` turns a predicted length into that integer. `AgedAdmissionQueue` sits in the gateway and decides which request is released to the engine next.

Aged ordering needs no re-sorting. The effective score `pred - rate * (now - arrival)` ranks requests the same way as the static key `pred + rate * arrival`, because `now` is shared by everything in the queue. A binary heap on the static key is exact.

Fit a predictor and order two requests (run from the repository root; downloads the dataset to `data/` on first use):

```python
from lenpred.data import load_dolly, split_records
from lenpred.predictor import LengthPredictor
from lenpred.vllm_integration import AgedAdmissionQueue, PriorityScorer

splits = split_records(load_dolly("data"), seed=42)
predictor = LengthPredictor().fit(splits.train, splits.val)

scorer = PriorityScorer(predictor, bucket_tokens=1)
queue = AgedAdmissionQueue(aging_tokens_per_sec=7.5)

prompts = [
    "Write a detailed essay on the history of the Roman Empire.",
    "Is Norway a country? Answer yes or no.",
]
for prompt in prompts:
    queue.push(prompt, pred_tokens=scorer.predicted_tokens(prompt))

while len(queue):
    prompt = queue.pop()              # lowest aged score first
    priority = scorer.score(prompt)   # integer, lower = served sooner
    print(priority, prompt)
# 30 Is Norway a country? Answer yes or no.
# 138 Write a detailed essay on the history of the Roman Empire.
```

Send the priority to a vLLM server:

```bash
vllm serve <model> --scheduling-policy priority
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
client.chat.completions.create(
    model="<model>",
    messages=[{"role": "user", "content": prompt}],
    extra_body={"priority": priority},
)
```

`vllm_integration.py` also has `build_openai_payload` (builds the request body with `priority` set), `generate_with_priority` (for `AsyncLLMEngine.generate(..., priority=p)`), and `PriorityMiddleware` (ASGI middleware that injects `priority` into `/v1/chat/completions` and `/v1/completions` bodies that do not already carry one). The module does not import vLLM, and the vLLM and `openai` packages are not dependencies of this repo. The tests exercise these helpers against stubs, not a running vLLM server.

## Quickstart

CPU-only. Requires Python >= 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv run pytest -v
```

Runs 25 tests. They are offline: they use a small synthetic generator in `data.py`, not the dataset. Measured: 25 passed in 1.21 s.

```bash
uv run python -m lenpred.benchmark
```

This does the full pipeline:

1. Downloads `databricks-dolly-15k` (15,011 records) to `data/` and tokenizes it with `tiktoken` `cl100k_base`.
2. Splits 10,000 / 2,000 / 3,011 (train / val / test, seed 42) and trains the predictor.
3. Estimates capacity, then tunes the aging rate on a validation-split workload.
4. Runs the load sweep (0.7x, 0.9x, 1.1x, 1.3x, 1.5x capacity, n=1,500 per point), the 1.4x burst (n=2,000), the aging sweep (10 rates), and the 5-seed check.
5. Writes `results/benchmark_dolly15k.json`, `results/ttft_overload_comparison.png`, and `results/predictor_and_cdf.png`.

The committed JSON records a runtime of 4.1 s for this command. The first `uv run` also creates the virtualenv, which is not included in that figure.

Options: `--out DIR`, `--data DIR`, `--seed N`, `--no-plot`. The same entry point is installed as `lenpred-bench`.

Re-running reproduces the simulator numbers exactly for a given seed and dataset file (SHA-256 `2df90833...f794ec`, recorded in the JSON). Predictor latency is wall-clock and will change from run to run.

## Repository layout

| Path | Contents |
|---|---|
| `src/lenpred/data.py` | Dataset download, tokenization, deterministic split. Synthetic generator for unit tests only. |
| `src/lenpred/predictor.py` | `LengthPredictor`: fit, batch `predict`, single-request `predict_one`, evaluation, latency measurement. |
| `src/lenpred/simulator.py` | Discrete-iteration continuous-batching replay simulator. Policies: `fcfs`, `sjf_pred`, `lenpred_aged`, `oracle_sjf`. |
| `src/lenpred/vllm_integration.py` | `PriorityScorer`, `AgedAdmissionQueue`, `PriorityMiddleware`, `build_openai_payload`, `generate_with_priority`. |
| `src/lenpred/benchmark.py` | The benchmark pipeline above. |
| `src/lenpred/plot.py` | Renders both PNGs from the JSON. |
| `tests/test_lenpred.py` | 25 tests: split determinism, train-only vocabulary, fast path vs batch path, simulator invariants, KV budget under pressure, queue ordering, middleware. |
| `results/benchmark_dolly15k.json` | Every number in this README, plus per-request TTFTs for the burst. |
| `results/*.png` | The two figures above. |

## Limitations and what this repo is not

> [!NOTE]
> The scheduling results come from a simulator. No GPU was timed. Use them to compare policies against each other, not to predict absolute latency on your hardware.

- **Simulated timing.** The replay simulator is a discrete-iteration continuous-batching model: `max_num_seqs=32`, `max_num_batched_tokens=2048`, a 16,384-token KV cache, and a step time of `0.010 s + 6e-5 s * prefill_tokens + 4e-7 s * decode_context_tokens`. The constants were chosen to be in the range of an ~8B model on one datacenter GPU. They were not fitted to measurements. Only predictor latency is measured wall-clock.
- **Short responses, so almost no KV pressure.** Test-split responses have a median of 44 tokens and a p99 of 561. Preemption fires 0 times in the four headline burst runs and in the whole load sweep. Across the aging sweep it fires 6 times in total (at 1, 2, and 3 tok/s). The seed-robustness runs do not record preemption counts. Eviction and preemption are exercised separately in `tests/test_lenpred.py` with a 2,000-token KV cache. A workload with long generations would stress this path and may rank the policies differently.
- **vLLM priority is static.** `--scheduling-policy priority` fixes a request's priority at arrival and does not re-age it while it waits in the engine. To get aging you need either the included pre-admission `AgedAdmissionQueue`, releasing requests so the engine's own queue stays short, or a scheduler hook inside the engine that recomputes priority each step. The simulator applies aged ordering to the whole waiting queue, which corresponds to the second option or to a gateway queue that holds everything not yet running.
- **Aging bounds starvation but not tightly at low rates.** With `rate > 0` a request with prediction `p` can only be overtaken by requests arriving within `p / rate` seconds of it. At 7.5 tok/s the measured max wait is still 52.21 s against 19.41 s for FCFS.
- **One dataset, one tokenizer.** Lengths are reference responses from `databricks-dolly-15k` counted in `cl100k_base` tokens. They are not generations from a served model, and the predictor has not been evaluated on any other distribution.
- **Not the original prototype.** The internal prototype this work started from was trained on private production prompts. It is not included here, and no private data or weights are. This repository is an independent public implementation on open data.

## License

Code: MIT, see [LICENSE](LICENSE). The dataset, `databricks/databricks-dolly-15k`, is CC-BY-SA-3.0 and is downloaded at run time, not redistributed here.
