"""Integrating lenpred with vLLM's ``--scheduling-policy priority``.

vLLM (when started with ``--scheduling-policy priority``) orders its waiting queue
by ``(priority, arrival_time)`` where a **lower integer is served first**. The
value can be passed per request:

* offline / engine API: ``AsyncLLMEngine.generate(prompt, sampling_params,
  request_id, priority=p)`` (and ``LLM.generate(..., priority=[...])``);
* OpenAI-compatible server: a top-level ``"priority"`` field in the JSON body
  (with the OpenAI Python client: ``extra_body={"priority": p}``).

This module contains no hard dependency on vLLM. It provides:

* :class:`PriorityScorer` - predicted output length -> integer vLLM priority,
  with optional bucket quantization and a caller-side override;
* :func:`build_openai_payload`, :func:`generate_with_priority` and the ASGI
  :class:`PriorityMiddleware` - three ways a gateway attaches the priority;
* :class:`AgedAdmissionQueue` - a thin pre-admission queue that implements
  starvation-free aging.

Limitation (important)
----------------------
vLLM's built-in priority is **static**: it is fixed when the request arrives and
is not re-aged while the request waits inside the engine. Pure "shortest
predicted first" can therefore starve long requests under sustained overload.
To get aging you need either

1. a thin pre-admission queue in the gateway (:class:`AgedAdmissionQueue`) that
   keeps the engine's own queue short (e.g. ~``max_num_seqs`` in flight) and
   releases requests in aged order, or
2. a small scheduler hook in vLLM that recomputes priority each step.

Aged ordering is cheap: ``pred - rate * (now - arrival)`` ranks exactly like the
static key ``pred + rate * arrival`` because ``now`` is shared by all waiting
requests, so a plain binary heap is exact.
"""

from __future__ import annotations

import heapq
import itertools
import json
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from lenpred.predictor import LengthPredictor

TokenCounter = Callable[[str], int]


def _approx_tokens(text: str) -> int:
    """Fallback token estimate (~4 chars/token) when no tokenizer is supplied."""
    return max(1, len(text) // 4)


@dataclass
class PriorityScorer:
    """Turn a :class:`LengthPredictor` output into an integer vLLM priority.

    ``priority = round(pred_tokens / bucket_tokens)`` clipped to
    ``[min_priority, max_priority]``. With ``bucket_tokens=1`` the priority is the
    predicted length itself; larger buckets make requests of similar length tie,
    so vLLM falls back to arrival order inside a bucket (FCFS within a bucket).
    """

    predictor: LengthPredictor
    bucket_tokens: int = 1
    min_priority: int = 0
    max_priority: int = 1_000_000
    token_counter: TokenCounter = _approx_tokens

    def predicted_tokens(self, prompt: str, prompt_tokens: int | None = None) -> float:
        if prompt_tokens is None:
            prompt_tokens = self.token_counter(prompt)
        return self.predictor.predict_one(prompt, prompt_tokens)

    def priority_from_tokens(self, pred_tokens: float) -> int:
        bucket = max(1, int(self.bucket_tokens))
        p = int(round(pred_tokens / bucket))
        return max(self.min_priority, min(self.max_priority, p))

    def score(
        self,
        prompt: str,
        prompt_tokens: int | None = None,
        override: int | None = None,
    ) -> int:
        """vLLM priority for one request (lower = sooner).

        ``override`` (e.g. a trusted ``x-priority`` header or an explicit
        ``priority`` already in the request) wins over the prediction.
        """
        if override is not None:
            return int(override)
        return self.priority_from_tokens(self.predicted_tokens(prompt, prompt_tokens))


def prompt_from_messages(messages: list[Mapping[str, Any]]) -> str:
    """Flatten OpenAI chat ``messages`` into the text the predictor scores."""
    parts = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, list):  # multi-part content
            content = " ".join(
                c.get("text", "") for c in content if isinstance(c, Mapping)
            )
        parts.append(str(content))
    return "\n\n".join(p for p in parts if p)


def build_openai_payload(
    scorer: PriorityScorer,
    model: str,
    messages: list[Mapping[str, Any]],
    **extra: Any,
) -> dict:
    """OpenAI-compatible ``/v1/chat/completions`` body for a vLLM server.

    With the official OpenAI client the same thing is
    ``client.chat.completions.create(model=..., messages=..., extra_body={"priority": p})``.
    """
    body = {"model": model, "messages": messages, **extra}
    override = body.get("priority")
    body["priority"] = scorer.score(prompt_from_messages(messages), override=override)
    return body


async def generate_with_priority(
    engine: Any,
    prompt: str,
    sampling_params: Any,
    request_id: str,
    scorer: PriorityScorer,
    prompt_tokens: int | None = None,
):
    """Stream from ``vllm.AsyncLLMEngine`` with a lenpred priority (duck-typed)."""
    priority = scorer.score(prompt, prompt_tokens)
    async for out in engine.generate(
        prompt, sampling_params, request_id, priority=priority
    ):
        yield out


class PriorityMiddleware:
    """Minimal ASGI middleware: inject ``"priority"`` into chat/completions bodies.

    Wrap any ASGI app (e.g. a proxy in front of ``vllm serve --scheduling-policy
    priority``). Requests that already carry ``"priority"`` are left untouched.
    """

    PATHS = ("/v1/chat/completions", "/v1/completions")

    def __init__(self, app: Callable[..., Awaitable[None]], scorer: PriorityScorer):
        self.app = app
        self.scorer = scorer

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("path") not in self.PATHS:
            await self.app(scope, receive, send)
            return
        chunks = []
        more = True
        while more:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            more = msg.get("more_body", False)
        raw = b"".join(chunks)
        try:
            body = json.loads(raw or b"{}")
            if isinstance(body, dict) and "priority" not in body:
                if "messages" in body:
                    text = prompt_from_messages(body["messages"])
                else:
                    text = str(body.get("prompt", ""))
                body["priority"] = self.scorer.score(text)
                raw = json.dumps(body).encode()
        except (ValueError, TypeError):
            pass  # not JSON: forward unchanged and let the server reject it
        headers = [
            (k, v) for k, v in scope.get("headers", []) if k.lower() != b"content-length"
        ]
        headers.append((b"content-length", str(len(raw)).encode()))
        scope = {**scope, "headers": headers}
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


@dataclass(order=True)
class _Entry:
    key: float
    seq: int
    arrival: float = field(compare=False)
    pred_tokens: float = field(compare=False)
    item: Any = field(compare=False)


class AgedAdmissionQueue:
    """Thread-safe, starvation-free aged-SJF queue for a gateway.

    ``effective(now) = pred_tokens - aging_tokens_per_sec * (now - arrival)``;
    lowest effective score is released first. Ties break by insertion order.

    Starvation bound: with ``rate > 0``, a request with prediction ``p`` that
    arrived at ``a`` is ordered ahead of every request arriving after
    ``a + p / rate`` (their keys are at least ``1 + rate * arrival``). Only a
    finite set of requests can ever overtake it, so it cannot starve. With
    ``rate == 0`` this degenerates to pure predicted-SJF (no bound).

    Typical use: release requests to vLLM only while fewer than ``max_in_flight``
    are in the engine, so the engine queue stays short and ordering happens here.
    """

    def __init__(self, aging_tokens_per_sec: float = 15.0, clock: Callable[[], float] = time.monotonic):
        if aging_tokens_per_sec < 0:
            raise ValueError("aging_tokens_per_sec must be >= 0")
        self.aging = float(aging_tokens_per_sec)
        self.clock = clock
        self._heap: list[_Entry] = []
        self._seq = itertools.count()
        self._lock = threading.Lock()

    def push(self, item: Any, pred_tokens: float, arrival: float | None = None) -> None:
        arrival = self.clock() if arrival is None else float(arrival)
        key = float(pred_tokens) + self.aging * arrival
        with self._lock:
            heapq.heappush(
                self._heap, _Entry(key, next(self._seq), arrival, float(pred_tokens), item)
            )

    def pop(self) -> Any:
        with self._lock:
            if not self._heap:
                raise IndexError("pop from empty AgedAdmissionQueue")
            return heapq.heappop(self._heap).item

    def effective_scores(self, now: float | None = None) -> list[tuple[Any, float]]:
        """Snapshot of (item, effective score) in release order (for debugging)."""
        now = self.clock() if now is None else now
        with self._lock:
            entries = sorted(self._heap)
        return [(e.item, e.pred_tokens - self.aging * (now - e.arrival)) for e in entries]

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)
