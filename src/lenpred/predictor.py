"""CPU-only output-length predictor.

Model: ``[TF-IDF word 1-2 grams | standardized structural features] -> Ridge``
regressing ``log1p(output_tokens)``. ``alpha`` is chosen on the validation split
only; the vectorizer and the scaler are fit on the training split only.

``predict_one`` is a hand-rolled, allocation-light path that is numerically
identical to the batch sklearn path (verified in the tests) but avoids sklearn's
per-call overhead, so a single prediction costs well under a millisecond.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from lenpred.data import Record

ALPHAS: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0, 30.0)

_CUES: dict[str, re.Pattern[str]] = {
    "cue_list": re.compile(r"\b(list|bullet|enumerate|name (some|a few|several)|give me \w+ )"),
    "cue_explain": re.compile(r"\b(explain|why|how does|how do|describe|elaborate)\b"),
    "cue_summarize": re.compile(r"\b(summari[sz]e|summary|tl;?dr|in (one|a) sentence|briefly)\b"),
    "cue_classify": re.compile(r"\b(classify|categori[sz]e|which (of|one)|identify which)\b"),
    "cue_code": re.compile(r"\b(code|python|function|sql|javascript|program|script)\b"),
    "cue_yes_no": re.compile(r"^(is|are|was|were|do|does|did|can|could|should|will|has|have)\b"),
    "cue_wh": re.compile(r"^(what|who|when|where|which)\b"),
    "cue_write": re.compile(r"\b(write|compose|draft|story|poem|essay|letter|email)\b"),
    "cue_brainstorm": re.compile(r"\b(brainstorm|ideas|suggest|recommend)\b"),
}
DENSE_FEATURES: tuple[str, ...] = (
    "prompt_tokens_k",
    "log1p_prompt_tokens",
    "log1p_char_len",
    "log1p_line_count",
    "has_context",
    "log1p_word_count",
    *_CUES.keys(),
)


def dense_features(prompt: str, prompt_tokens: int) -> list[float]:
    """Structural prompt features. Uses only information available at request time."""
    instruction = prompt.split("\n\n", 1)[0].strip().lower()
    feats = [
        min(prompt_tokens, 8192) / 1000.0,
        math.log1p(prompt_tokens),
        math.log1p(len(prompt)),
        math.log1p(prompt.count("\n") + 1),
        1.0 if "\n\n" in prompt else 0.0,
        math.log1p(len(prompt.split())),
    ]
    feats.extend(1.0 if pat.search(instruction) else 0.0 for pat in _CUES.values())
    return feats


@dataclass
class EvalReport:
    n: int
    spearman_rho: float
    kendall_tau: float
    pearson_r_log: float
    mae_tokens: float
    median_ae_tokens: float
    within_2x: float

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class LengthPredictor:
    def __init__(
        self,
        max_features: int = 12_000,
        alphas: Sequence[float] = ALPHAS,
        max_tokens: int = 1024,
    ) -> None:
        self.max_features = max_features
        self.alphas = tuple(alphas)
        self.max_tokens = max_tokens
        self.alpha_: float | None = None
        self.val_mae_log_by_alpha_: dict[float, float] = {}
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def _design(self, records: Sequence[Record]) -> sp.csr_matrix:
        text = self.vectorizer_.transform([r.prompt for r in records])
        dense = np.asarray(
            [dense_features(r.prompt, r.prompt_tokens) for r in records], dtype=np.float64
        )
        dense = self.scaler_.transform(dense)
        return sp.hstack([text, sp.csr_matrix(dense)], format="csr")

    def fit(self, train: Sequence[Record], val: Sequence[Record]) -> "LengthPredictor":
        """Fit vectorizer/scaler on ``train``; choose alpha on ``val``; refit on train."""
        self.vectorizer_ = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_features,
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float64,
        )
        self.vectorizer_.fit([r.prompt for r in train])
        self.scaler_ = StandardScaler().fit(
            np.asarray([dense_features(r.prompt, r.prompt_tokens) for r in train])
        )
        x_tr = self._design(train)
        x_va = self._design(val)
        y_tr = np.log1p([r.output_tokens for r in train])
        y_va = np.log1p([r.output_tokens for r in val])

        best = None
        for a in self.alphas:
            m = Ridge(alpha=a).fit(x_tr, y_tr)
            err = float(np.mean(np.abs(m.predict(x_va) - y_va)))
            self.val_mae_log_by_alpha_[a] = err
            if best is None or err < best[0]:
                best = (err, a, m)
        assert best is not None
        _, self.alpha_, self.model_ = best
        self._build_fast_path()
        self._fitted = True
        return self

    def _build_fast_path(self) -> None:
        n_text = len(self.vectorizer_.vocabulary_)
        coef = self.model_.coef_
        self._analyzer = self.vectorizer_.build_analyzer()
        self._vocab = self.vectorizer_.vocabulary_
        self._idf = self.vectorizer_.idf_.tolist()
        self._coef_text = coef[:n_text].tolist()
        self._dense_mean = self.scaler_.mean_.tolist()
        self._dense_scale = self.scaler_.scale_.tolist()
        self._coef_dense = coef[n_text:].tolist()
        self._intercept = float(self.model_.intercept_)

    # -------------------------------------------------------------- predict
    def _to_tokens(self, log_pred: np.ndarray | float) -> np.ndarray | float:
        return np.clip(np.expm1(log_pred), 1.0, float(self.max_tokens))

    def predict(self, records: Sequence[Record]) -> np.ndarray:
        """Batch prediction of output tokens (float, clipped to [1, max_tokens])."""
        self._check()
        return self._to_tokens(self.model_.predict(self._design(records)))

    def predict_one(self, prompt_text: str, prompt_tokens: int) -> float:
        """Single-request prediction (the gateway hot path)."""
        counts = Counter(t for t in self._analyzer(prompt_text) if t in self._vocab)
        num = 0.0
        sq = 0.0
        idf, coef, vocab = self._idf, self._coef_text, self._vocab
        for term, c in counts.items():
            j = vocab[term]
            w = (1.0 + math.log(c)) * idf[j]
            num += w * coef[j]
            sq += w * w
        y = self._intercept + (num / math.sqrt(sq) if sq > 0.0 else 0.0)
        for v, m, s, b in zip(
            dense_features(prompt_text, prompt_tokens),
            self._dense_mean,
            self._dense_scale,
            self._coef_dense,
        ):
            y += (v - m) / s * b
        return float(min(max(math.expm1(y), 1.0), float(self.max_tokens)))

    # ------------------------------------------------------------- evaluate
    def evaluate(self, records: Sequence[Record]) -> EvalReport:
        pred = self.predict(records)
        true = np.asarray([r.output_tokens for r in records], dtype=np.float64)
        ratio = np.maximum(pred / true, true / pred)
        return EvalReport(
            n=len(records),
            spearman_rho=float(stats.spearmanr(pred, true).statistic),
            kendall_tau=float(stats.kendalltau(pred, true).statistic),
            pearson_r_log=float(stats.pearsonr(np.log1p(pred), np.log1p(true)).statistic),
            mae_tokens=float(np.mean(np.abs(pred - true))),
            median_ae_tokens=float(np.median(np.abs(pred - true))),
            within_2x=float(np.mean(ratio <= 2.0)),
        )

    def benchmark_latency_ms(
        self, records: Sequence[Record], n: int = 2_000, warmup: int = 200
    ) -> dict:
        """Wall-clock latency of ``predict_one`` on this CPU, one request at a time."""
        self._check()
        sample = [records[i % len(records)] for i in range(n + warmup)]
        for r in sample[:warmup]:
            self.predict_one(r.prompt, r.prompt_tokens)
        times = np.empty(n)
        for i, r in enumerate(sample[warmup:]):
            t0 = time.perf_counter_ns()
            self.predict_one(r.prompt, r.prompt_tokens)
            times[i] = (time.perf_counter_ns() - t0) / 1e6
        return {
            "n": n,
            "p50_ms": float(np.percentile(times, 50)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
            "mean_ms": float(times.mean()),
            "max_ms": float(times.max()),
        }

    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError("LengthPredictor is not fitted; call fit(train, val) first")
