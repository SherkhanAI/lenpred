"""Discrete-iteration replay simulator of vLLM-style continuous batching.

What is modelled
----------------
* One engine iteration ("step") at a time, as in vLLM's scheduler loop.
* At most ``max_num_seqs`` running sequences.
* A per-step token budget ``max_num_batched_tokens``: every decoding sequence
  costs 1 token; the remainder is spent on chunked prefill of admitted requests
  (in admission order).
* A KV cache of ``kv_cache_tokens`` tokens. A waiting request is admitted only if
  ``kv_used + prompt_tokens (+ already generated tokens) + 1 <= kv_cache_tokens``;
  if the head of the queue does not fit, admission stops for this step (vLLM does
  not skip ahead). Every decoded token grows ``kv_used`` by 1; on completion the
  request's tokens are freed. If decode growth would overflow the cache, running
  requests are preempted (recompute-style, as in vLLM V1): the policy-worst
  running request is evicted, keeps its generated tokens, and re-enters the queue.
* Step latency::

      step_s = base_overhead_s
             + prefill_s_per_tok * prefill_tokens_this_step
             + decode_s_per_tok  * kv_tokens_attended_by_decoding_seqs

What is NOT modelled
--------------------
This is a simplified replay model, **not** measured GPU wall-clock. Constants are
chosen to be in the range of a ~8B dense model on one modern datacenter GPU
(~10-20 ms decode steps at batch 32, ~15-20k prefill tok/s) but no real hardware
was timed. Absolute seconds are therefore illustrative; *relative* comparisons
between policies on identical arrivals are the point of the benchmark.

Policies (lower key = admitted first)
-------------------------------------
* ``fcfs``          key = arrival time
* ``sjf_pred``      key = predicted output tokens
* ``lenpred_aged``  effective = pred - aging_tokens_per_sec * wait_s.
  Since ``wait_s = now - arrival`` and ``now`` is common to every queued request,
  ordering by ``pred + aging_tokens_per_sec * arrival`` is *identical* at every
  instant, so a static heap key gives exact aged-SJF ordering in O(log n).
* ``oracle_sjf``    key = true output tokens (omniscient lower-bound reference)
"""

from __future__ import annotations

import heapq
import math
from dataclasses import asdict, dataclass, field

import numpy as np

POLICIES: tuple[str, ...] = ("fcfs", "sjf_pred", "lenpred_aged", "oracle_sjf")


@dataclass(frozen=True)
class SimConfig:
    max_num_seqs: int = 32
    max_num_batched_tokens: int = 2048
    kv_cache_tokens: int = 16_384
    base_overhead_s: float = 0.010
    prefill_s_per_tok: float = 6.0e-5
    decode_s_per_tok: float = 4.0e-7
    max_output_tokens: int = 1024
    short_max_tokens: int = 40
    long_min_tokens: int = 150

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimResult:
    policy: str
    aging_tokens_per_sec: float
    metrics: dict
    invariants: dict
    ttft_s: np.ndarray = field(repr=False)
    e2e_s: np.ndarray = field(repr=False)
    wait_s: np.ndarray = field(repr=False)


def prepare_lengths(
    prompt_tokens, output_tokens, cfg: SimConfig
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Clip lengths so any single request fits an empty KV cache.

    Output is clipped to ``max_output_tokens`` (the ``max_tokens`` sampling cap);
    prompt is clipped to ``kv_cache_tokens - max_output_tokens`` (the oversized-
    prompt guard). Returns (prompt, output, n_prompt_clipped, n_output_clipped).
    """
    p = np.asarray(prompt_tokens, dtype=np.int64)
    o = np.asarray(output_tokens, dtype=np.int64)
    p_cap = cfg.kv_cache_tokens - cfg.max_output_tokens - 1
    if p_cap < 1:
        raise ValueError("kv_cache_tokens too small for max_output_tokens")
    n_pc = int((p > p_cap).sum())
    n_oc = int((o > cfg.max_output_tokens).sum())
    return (
        np.clip(p, 1, p_cap),
        np.clip(o, 1, cfg.max_output_tokens),
        n_pc,
        n_oc,
    )


def poisson_arrivals(n: int, rate_rps: float, seed: int) -> np.ndarray:
    """``n`` Poisson arrival timestamps (seconds) with rate ``rate_rps``, starting at 0."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / rate_rps, size=n)
    gaps[0] = 0.0
    return np.cumsum(gaps)


def _policy_key(policy: str, arrival: float, pred: float, true_out: int, aging: float):
    if policy == "fcfs":
        return arrival
    if policy == "sjf_pred":
        return pred
    if policy == "lenpred_aged":
        return pred + aging * arrival
    if policy == "oracle_sjf":
        return float(true_out)
    raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")


def simulate(
    prompt_tokens,
    output_tokens,
    pred_tokens,
    arrivals,
    policy: str,
    cfg: SimConfig = SimConfig(),
    aging_tokens_per_sec: float = 15.0,
) -> SimResult:
    """Replay one workload under one admission policy."""
    p_tok, o_tok, n_pclip, n_oclip = prepare_lengths(prompt_tokens, output_tokens, cfg)
    pred = np.asarray(pred_tokens, dtype=np.float64)
    arr = np.asarray(arrivals, dtype=np.float64)
    n = len(arr)
    if not (len(p_tok) == len(o_tok) == len(pred) == n):
        raise ValueError("length mismatch between workload arrays")
    order = np.argsort(arr, kind="stable")
    aging = float(aging_tokens_per_sec) if policy == "lenpred_aged" else 0.0

    p_l = p_tok.tolist()
    o_l = o_tok.tolist()
    keys = [
        (_policy_key(policy, float(arr[i]), float(pred[i]), o_l[i], aging), float(arr[i]), i)
        for i in range(n)
    ]

    generated = [0] * n
    kv = [0] * n
    prefill_left = [0] * n
    first_admit = [math.nan] * n
    first_tok = [math.nan] * n
    finish = [math.nan] * n

    waiting: list = []
    running: list[int] = []
    kv_used = 0
    kv_peak = 0
    t = 0.0
    nxt = 0
    done = 0
    steps = 0
    preemptions = 0
    admit_violations = 0

    while done < n:
        while nxt < n and arr[order[nxt]] <= t:
            i = int(order[nxt])
            heapq.heappush(waiting, keys[i])
            nxt += 1
        if not running and not waiting:
            t = float(arr[order[nxt]])
            continue

        # 1) Make room for this step's decode tokens (preempt policy-worst).
        preempted_now = False
        n_dec = sum(1 for i in running if prefill_left[i] == 0)
        while running and kv_used + n_dec > cfg.kv_cache_tokens:
            victim = max(running, key=lambda j: keys[j])
            running.remove(victim)
            if prefill_left[victim] == 0:
                n_dec -= 1
            kv_used -= kv[victim]
            kv[victim] = 0
            prefill_left[victim] = 0
            heapq.heappush(waiting, keys[victim])
            preemptions += 1
            preempted_now = True

        # 2) Admit from the queue (skipped on steps that preempted, as in vLLM).
        if not preempted_now:
            while waiting and len(running) < cfg.max_num_seqs:
                i = waiting[0][2]
                need = p_l[i] + generated[i]  # recompute after preemption
                if kv_used + n_dec + need + 1 > cfg.kv_cache_tokens:
                    break  # head-of-line does not fit; do not skip ahead
                heapq.heappop(waiting)
                kv[i] = need + 1  # prompt (+ recomputed tokens) + next-token slot
                kv_used += kv[i]
                prefill_left[i] = need
                if math.isnan(first_admit[i]):
                    first_admit[i] = t
                running.append(i)
        if kv_used > cfg.kv_cache_tokens:
            admit_violations += 1

        # 3) Spend the token budget: decodes first, then chunked prefill.
        decoding = [i for i in running if prefill_left[i] == 0]
        budget = cfg.max_num_batched_tokens - len(decoding)
        prefill_toks = 0
        finishing_prefill = []
        for i in running:
            if prefill_left[i] > 0 and budget > 0:
                c = min(prefill_left[i], budget)
                prefill_left[i] -= c
                budget -= c
                prefill_toks += c
                if prefill_left[i] == 0:
                    finishing_prefill.append(i)
        decode_ctx = sum(kv[i] for i in decoding)
        t += (
            cfg.base_overhead_s
            + cfg.prefill_s_per_tok * prefill_toks
            + cfg.decode_s_per_tok * decode_ctx
        )
        steps += 1

        # 4) Emit tokens.
        finished = []
        for i in decoding:
            generated[i] += 1
            kv[i] += 1
            kv_used += 1
            if generated[i] >= o_l[i]:
                finished.append(i)
        for i in finishing_prefill:  # prefill completion samples one token
            generated[i] += 1
            if math.isnan(first_tok[i]):
                first_tok[i] = t
            if generated[i] >= o_l[i]:
                finished.append(i)
        kv_peak = max(kv_peak, kv_used)
        if kv_used > cfg.kv_cache_tokens:
            admit_violations += 1
        for i in finished:
            finish[i] = t
            kv_used -= kv[i]
            kv[i] = 0
            running.remove(i)
            done += 1

    first_admit_a = np.asarray(first_admit)
    ttft = np.asarray(first_tok) - arr
    e2e = np.asarray(finish) - arr
    wait = first_admit_a - arr
    invariants = {
        "all_completed": bool(np.isfinite(e2e).all() and done == n),
        "kv_within_budget": bool(admit_violations == 0 and kv_peak <= cfg.kv_cache_tokens),
        "kv_freed_at_end": bool(kv_used == 0),
        "ttft_le_e2e": bool(np.all(ttft <= e2e + 1e-12)),
        "ttft_positive": bool(np.all(ttft > 0)),
        "tokens_conserved": bool(np.array_equal(np.asarray(generated), o_tok)),
        "kv_peak_tokens": int(kv_peak),
        "prompts_clipped": n_pclip,
        "outputs_clipped": n_oclip,
    }
    short = o_tok <= cfg.short_max_tokens
    long_ = o_tok >= cfg.long_min_tokens
    makespan = float(np.nanmax(finish) - arr.min())
    pct = lambda x, q: float(np.percentile(x, q)) if len(x) else math.nan  # noqa: E731
    metrics = {
        "n": n,
        "ttft_p50_s": pct(ttft, 50),
        "ttft_p90_s": pct(ttft, 90),
        "ttft_p95_s": pct(ttft, 95),
        "ttft_p99_s": pct(ttft, 99),
        "ttft_mean_s": float(ttft.mean()),
        "ttft_max_s": float(ttft.max()),
        "e2e_p50_s": pct(e2e, 50),
        "e2e_p95_s": pct(e2e, 95),
        "e2e_p99_s": pct(e2e, 99),
        "n_short": int(short.sum()),
        "n_long": int(long_.sum()),
        "short_ttft_p50_s": pct(ttft[short], 50),
        "long_ttft_p95_s": pct(ttft[long_], 95),
        "max_wait_s": float(np.nanmax(wait)),
        "throughput_tok_s": float(o_tok.sum() / makespan),
        "makespan_s": makespan,
        "steps": steps,
        "preemptions": preemptions,
    }
    return SimResult(policy, aging, metrics, invariants, ttft, e2e, wait)


def estimate_capacity_rps(prompt_tokens, output_tokens, cfg: SimConfig = SimConfig()) -> float:
    """Sustainable request rate: requests/s when FCFS drains a fully saturated queue.

    Every request arrives at t=0 and FCFS serves them; capacity = n / makespan.
    The load factor of a workload is defined relative to this number.
    """
    n = len(prompt_tokens)
    res = simulate(
        prompt_tokens, output_tokens, np.zeros(n), np.zeros(n), "fcfs", cfg
    )
    return n / res.metrics["makespan_s"]
