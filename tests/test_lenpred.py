"""Offline test suite (no network, no tokenizer download): synthetic data only."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from lenpred.data import Record, split_records, synthetic_records
from lenpred.predictor import LengthPredictor
from lenpred.simulator import (
    POLICIES,
    SimConfig,
    estimate_capacity_rps,
    poisson_arrivals,
    simulate,
)
from lenpred.vllm_integration import (
    AgedAdmissionQueue,
    PriorityMiddleware,
    PriorityScorer,
    build_openai_payload,
)


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def splits():
    return split_records(synthetic_records(3_000, seed=1), seed=42, n_train=2_000, n_val=500)


@pytest.fixture(scope="module")
def predictor(splits):
    return LengthPredictor(max_features=2_000).fit(splits.train, splits.val)


@pytest.fixture(scope="module")
def overload(splits, predictor):
    cfg = SimConfig()
    test = splits.test
    p = np.array([r.prompt_tokens for r in test])
    o = np.array([r.output_tokens for r in test])
    pr = predictor.predict(test)
    cap = estimate_capacity_rps(p, o, cfg)
    arr = poisson_arrivals(len(test), 1.4 * cap, seed=7)
    runs = {pol: simulate(p, o, pr, arr, pol, cfg, aging_tokens_per_sec=15.0) for pol in POLICIES}
    return cfg, (p, o, pr, arr), runs


# ---------------------------------------------------------------- data
def test_split_is_deterministic_and_disjoint():
    recs = synthetic_records(1_000, seed=3)
    a = split_records(recs, seed=42, n_train=600, n_val=200)
    b = split_records(recs, seed=42, n_train=600, n_val=200)
    assert [r.uid for r in a.test] == [r.uid for r in b.test]
    ids = [set(r.uid for r in s) for s in (a.train, a.val, a.test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(map(len, ids)) == 1_000


# ---------------------------------------------------------------- predictor
def test_predictor_learns_ranking(predictor, splits):
    ev = predictor.evaluate(splits.test)
    assert predictor.alpha_ in predictor.alphas
    assert ev.spearman_rho > 0.7  # synthetic cue -> length is learnable
    assert 0.0 <= ev.within_2x <= 1.0
    pred = predictor.predict(splits.test)
    assert pred.min() >= 1.0 and pred.max() <= predictor.max_tokens


def test_fast_path_matches_batch_path(predictor, splits):
    batch = predictor.predict(splits.test[:200])
    one = np.array([predictor.predict_one(r.prompt, r.prompt_tokens) for r in splits.test[:200]])
    np.testing.assert_allclose(one, batch, rtol=1e-9, atol=1e-9)


def test_zero_leakage_vocabulary_is_train_only(splits):
    marker = "zzqleakmarker"
    test = [
        Record(r.uid, r.prompt + f" {marker}", r.prompt_tokens, r.output_tokens)
        for r in splits.test
    ]
    p = LengthPredictor(max_features=2_000).fit(splits.train, splits.val)
    # fit never sees test text: the marker that exists only in test is not in the vocabulary
    assert all(marker not in term for term in p.vectorizer_.vocabulary_)
    assert np.isfinite(p.predict(test)).all()
    # fitting is a pure function of (train, val): refitting gives identical weights
    p2 = LengthPredictor(max_features=2_000).fit(splits.train, splits.val)
    np.testing.assert_array_equal(p.model_.coef_, p2.model_.coef_)


def test_alpha_selected_on_val_only(splits):
    p = LengthPredictor(max_features=2_000).fit(splits.train, splits.val)
    assert set(p.val_mae_log_by_alpha_) == set(p.alphas)
    assert p.alpha_ == min(p.val_mae_log_by_alpha_, key=p.val_mae_log_by_alpha_.get)


def test_latency_under_2ms(predictor, splits):
    lat = predictor.benchmark_latency_ms(splits.test, n=300, warmup=50)
    assert lat["p50_ms"] < 2.0
    assert lat["p50_ms"] <= lat["p95_ms"] <= lat["max_ms"]


def test_unfitted_predictor_raises():
    with pytest.raises(RuntimeError):
        LengthPredictor().predict([])


# ---------------------------------------------------------------- simulator
def test_invariants_hold_for_every_policy(overload):
    _, _, runs = overload
    for pol, res in runs.items():
        inv = res.invariants
        for key in ("all_completed", "kv_within_budget", "kv_freed_at_end",
                    "ttft_le_e2e", "ttft_positive", "tokens_conserved"):
            assert inv[key], (pol, key)
        assert np.all(res.wait_s >= 0)


def test_kv_budget_respected_under_pressure():
    """Tiny KV cache forces head-of-line blocking and preemption; budget must hold."""
    cfg = SimConfig(kv_cache_tokens=2_000, max_output_tokens=400)
    rng = np.random.default_rng(0)
    n = 300
    p = rng.integers(50, 900, n)
    o = rng.integers(1, 400, n)
    arr = np.sort(rng.uniform(0, 5, n))
    for pol in POLICIES:
        res = simulate(p, o, o.astype(float), arr, pol, cfg)
        assert res.invariants["kv_within_budget"], pol
        assert res.invariants["kv_peak_tokens"] <= cfg.kv_cache_tokens
        assert res.invariants["all_completed"], pol
        assert res.invariants["tokens_conserved"], pol


def test_oversized_prompt_guarded():
    cfg = SimConfig(kv_cache_tokens=4_096, max_output_tokens=512)
    p = np.array([100_000, 50, 60])
    o = np.array([10, 2_000, 5])
    res = simulate(p, o, np.ones(3), np.zeros(3), "fcfs", cfg)
    assert res.invariants["prompts_clipped"] == 1
    assert res.invariants["outputs_clipped"] == 1
    assert res.invariants["all_completed"] and res.invariants["kv_within_budget"]


def test_sjf_beats_fcfs_p50_under_overload(overload):
    _, _, runs = overload
    fcfs = runs["fcfs"].metrics["ttft_p50_s"]
    assert runs["oracle_sjf"].metrics["ttft_p50_s"] < 0.5 * fcfs
    assert runs["sjf_pred"].metrics["ttft_p50_s"] < 0.5 * fcfs
    assert runs["lenpred_aged"].metrics["ttft_p50_s"] < fcfs


def test_aging_bounds_max_wait_vs_pure_sjf(overload):
    _, _, runs = overload
    assert runs["lenpred_aged"].metrics["max_wait_s"] < runs["sjf_pred"].metrics["max_wait_s"]
    assert runs["lenpred_aged"].metrics["ttft_p99_s"] < runs["sjf_pred"].metrics["ttft_p99_s"]


def test_zero_aging_equals_pure_sjf(overload):
    cfg, (p, o, pr, arr), runs = overload
    a0 = simulate(p, o, pr, arr, "lenpred_aged", cfg, aging_tokens_per_sec=0.0)
    np.testing.assert_array_equal(a0.ttft_s, runs["sjf_pred"].ttft_s)


def test_policies_converge_at_low_load(splits, predictor):
    cfg = SimConfig()
    test = splits.test
    p = np.array([r.prompt_tokens for r in test])
    o = np.array([r.output_tokens for r in test])
    cap = estimate_capacity_rps(p, o, cfg)
    arr = poisson_arrivals(len(test), 0.3 * cap, seed=3)
    pr = predictor.predict(test)
    p50 = [simulate(p, o, pr, arr, pol, cfg).metrics["ttft_p50_s"] for pol in POLICIES]
    assert max(p50) - min(p50) < 0.05


def test_simulation_is_deterministic(overload):
    cfg, (p, o, pr, arr), runs = overload
    again = simulate(p, o, pr, arr, "lenpred_aged", cfg, aging_tokens_per_sec=15.0)
    np.testing.assert_array_equal(again.ttft_s, runs["lenpred_aged"].ttft_s)


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        simulate([1], [1], [1.0], [0.0], "lifo")


# ---------------------------------------------------------------- vLLM integration
def test_priority_monotone_in_predicted_length(predictor):
    scorer = PriorityScorer(predictor)
    preds = np.linspace(1, 1024, 200)
    pri = [scorer.priority_from_tokens(x) for x in preds]
    assert all(a <= b for a, b in zip(pri, pri[1:]))
    assert all(isinstance(x, int) for x in pri)


def test_priority_buckets_and_override(predictor):
    scorer = PriorityScorer(predictor, bucket_tokens=50, max_priority=10)
    assert scorer.priority_from_tokens(20) == 0
    assert scorer.priority_from_tokens(74) == 1
    assert scorer.priority_from_tokens(10_000) == 10
    assert scorer.score("anything", override=-3) == -3


def test_short_prompt_gets_higher_priority_than_long_one(predictor):
    scorer = PriorityScorer(predictor)
    short = scorer.score("Is Norway a country? Answer yes or no.", 10)
    long_ = scorer.score("Write a short story about chess and a planet.", 11)
    assert short < long_  # lower value = served first in vLLM


def test_openai_payload_sets_priority(predictor):
    scorer = PriorityScorer(predictor)
    body = build_openai_payload(scorer, "m", [{"role": "user", "content": "What is the capital of Norway?"}],
                                max_tokens=64)
    assert isinstance(body["priority"], int) and body["max_tokens"] == 64
    kept = build_openai_payload(scorer, "m", [{"role": "user", "content": "x"}], priority=7)
    assert kept["priority"] == 7


def test_asgi_middleware_injects_priority(predictor):
    scorer = PriorityScorer(predictor)
    seen = {}

    async def app(scope, receive, send):
        msg = await receive()
        seen["body"] = json.loads(msg["body"])
        seen["headers"] = dict(scope["headers"])

    mw = PriorityMiddleware(app, scorer)
    payload = json.dumps({"model": "m", "messages": [{"role": "user", "content": "Is tea a fruit?"}]}).encode()

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    async def send(_):
        pass

    scope = {"type": "http", "path": "/v1/chat/completions", "headers": [(b"content-length", b"1")]}
    asyncio.run(mw(scope, receive, send))
    assert isinstance(seen["body"]["priority"], int)
    assert int(seen["headers"][b"content-length"]) == len(json.dumps(seen["body"]).encode())


def test_aged_queue_orders_by_prediction_then_ages():
    q = AgedAdmissionQueue(aging_tokens_per_sec=10.0)
    q.push("long_old", pred_tokens=500, arrival=0.0)
    q.push("short_new", pred_tokens=20, arrival=10.0)
    q.push("mid_new", pred_tokens=200, arrival=10.0)
    # keys: 500, 120, 300 -> short_new, mid_new, long_old
    assert [q.pop() for _ in range(3)] == ["short_new", "mid_new", "long_old"]

    q.push("long_old", pred_tokens=500, arrival=0.0)
    q.push("short_late", pred_tokens=20, arrival=60.0)  # key 620 > 500
    assert q.pop() == "long_old"  # aged past the newcomer: no starvation
    assert len(q) == 1


def test_aged_queue_zero_rate_is_pure_sjf_and_fifo_ties():
    q = AgedAdmissionQueue(aging_tokens_per_sec=0.0)
    for name, pred, t in [("a", 50, 0.0), ("b", 10, 1.0), ("c", 50, 2.0), ("d", 10, 3.0)]:
        q.push(name, pred, arrival=t)
    assert [q.pop() for _ in range(4)] == ["b", "d", "a", "c"]
    with pytest.raises(IndexError):
        q.pop()


def test_aged_queue_effective_scores_match_order():
    q = AgedAdmissionQueue(aging_tokens_per_sec=5.0)
    q.push("x", 100, arrival=0.0)
    q.push("y", 40, arrival=8.0)
    snap = q.effective_scores(now=10.0)
    assert [s for _, s in snap] == sorted(s for _, s in snap)
    assert snap[0] == ("y", 40 - 5.0 * 2.0)


def test_aged_queue_rejects_negative_rate():
    with pytest.raises(ValueError):
        AgedAdmissionQueue(aging_tokens_per_sec=-1)
