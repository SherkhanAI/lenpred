"""Dataset loading for lenpred.

The published benchmark runs on ``databricks/databricks-dolly-15k`` (CC-BY-SA-3.0),
a fully public instruction/response dataset. Prompt and response lengths are
measured in ``tiktoken`` ``cl100k_base`` tokens.

A small synthetic generator is provided **only** for fast, offline unit tests.
It is never used by :mod:`lenpred.benchmark`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DOLLY_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/"
    "resolve/main/databricks-dolly-15k.jsonl"
)
DOLLY_FILENAME = "databricks-dolly-15k.jsonl"
DEFAULT_DATA_DIR = Path("data")

N_TRAIN = 10_000
N_VAL = 2_000


@dataclass(frozen=True)
class Record:
    """One request: the prompt text and its (true) prompt/output token counts."""

    uid: int
    prompt: str
    prompt_tokens: int
    output_tokens: int
    category: str = ""
    has_context: bool = False


@dataclass(frozen=True)
class Splits:
    train: list[Record]
    val: list[Record]
    test: list[Record]


def build_prompt(instruction: str, context: str | None) -> str:
    """Prompt text exactly as the predictor and the simulator see it."""
    instruction = (instruction or "").strip()
    context = (context or "").strip()
    if context:
        return f"{instruction}\n\n{context}"
    return instruction


def _download_curl(url: str, dest: Path) -> None:
    if shutil.which("curl") is None:
        raise RuntimeError("curl not found on PATH")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "-o", str(dest), url],
        check=True,
        timeout=600,
    )


def _download_urllib(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "lenpred/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f)


def download_dolly(data_dir: Path | str = DEFAULT_DATA_DIR) -> Path:
    """Download dolly-15k into ``data_dir`` once; return the cached path.

    ``curl -fsSL`` is the primary transport (it uses the OS trust store, which
    sidesteps the missing-CA-bundle problem of some macOS Python builds);
    ``urllib`` is the fallback.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / DOLLY_FILENAME
    if path.exists() and path.stat().st_size > 0:
        return path
    tmp = path.with_suffix(".part")
    errors: list[str] = []
    for fn in (_download_curl, _download_urllib):
        try:
            fn(DOLLY_URL, tmp)
            if tmp.stat().st_size == 0:
                raise RuntimeError("empty download")
            tmp.replace(path)
            return path
        except Exception as exc:  # noqa: BLE001 - try the next transport
            errors.append(f"{fn.__name__}: {exc}")
            tmp.unlink(missing_ok=True)
    raise RuntimeError("could not download dolly-15k:\n  " + "\n  ".join(errors))


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dolly(data_dir: Path | str = DEFAULT_DATA_DIR) -> list[Record]:
    """Load and tokenize dolly-15k (cl100k_base). Output tokens are >= 1."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    path = download_dolly(data_dir)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    prompts = [build_prompt(r.get("instruction", ""), r.get("context")) for r in rows]
    responses = [(r.get("response") or "").strip() for r in rows]
    p_tok = enc.encode_ordinary_batch(prompts)
    r_tok = enc.encode_ordinary_batch(responses)
    return [
        Record(
            uid=i,
            prompt=prompts[i],
            prompt_tokens=max(1, len(p_tok[i])),
            output_tokens=max(1, len(r_tok[i])),
            category=rows[i].get("category", ""),
            has_context=bool((rows[i].get("context") or "").strip()),
        )
        for i in range(len(rows))
    ]


def split_records(
    records: list[Record], seed: int = 42, n_train: int = N_TRAIN, n_val: int = N_VAL
) -> Splits:
    """Deterministic shuffled split: n_train / n_val / remainder (test)."""
    if n_train + n_val >= len(records):
        raise ValueError("not enough records for the requested split")
    perm = np.random.default_rng(seed).permutation(len(records))
    train = [records[i] for i in perm[:n_train]]
    val = [records[i] for i in perm[n_train : n_train + n_val]]
    test = [records[i] for i in perm[n_train + n_val :]]
    return Splits(train, val, test)


# --------------------------------------------------------------------------
# Synthetic fallback: OFFLINE UNIT TESTS ONLY (never used by the benchmark).
# --------------------------------------------------------------------------

_SYN_TEMPLATES = [
    # (template, log-mean output tokens)
    ("Is {x} a {y}? Answer yes or no.", np.log(6)),
    ("Classify each of the following as {y} or not: {x}", np.log(18)),
    ("What is the capital of {x}?", np.log(12)),
    ("Summarize the following text about {x} in one sentence.", np.log(40)),
    ("Give me a list of {y} related to {x}.", np.log(60)),
    ("Explain in detail how {x} works and why it matters for {y}.", np.log(220)),
    ("Write a short story about {x} and {y}.", np.log(320)),
    ("Write Python code that implements {x} for {y}.", np.log(180)),
]
_SYN_WORDS = [
    "photosynthesis", "a transformer", "the Roman empire", "jazz", "volcanoes",
    "black holes", "tea", "the stock market", "glaciers", "chess", "bees",
    "compilers", "tennis", "Kazakhstan", "Norway", "a kidney", "sorting",
]
_SYN_CATS = ["animal", "fruit", "sport", "country", "planet", "tool", "language"]


def synthetic_records(n: int = 2_000, seed: int = 0) -> list[Record]:
    """Cheap synthetic requests whose output length depends on the prompt cue."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        t_idx = int(rng.integers(len(_SYN_TEMPLATES)))
        tmpl, log_mu = _SYN_TEMPLATES[t_idx]
        prompt = tmpl.format(
            x=_SYN_WORDS[int(rng.integers(len(_SYN_WORDS)))],
            y=_SYN_CATS[int(rng.integers(len(_SYN_CATS)))],
        )
        has_ctx = bool(rng.random() < 0.3)
        if has_ctx:
            prompt += "\n\n" + " ".join(
                _SYN_WORDS[int(j)] for j in rng.integers(len(_SYN_WORDS), size=40)
            )
        out_tok = int(np.clip(np.round(np.exp(rng.normal(log_mu, 0.35))), 1, 1024))
        out.append(
            Record(
                uid=i,
                prompt=prompt,
                prompt_tokens=max(1, int(len(prompt.split()) * 1.3)),
                output_tokens=out_tok,
                category=f"syn{t_idx}",
                has_context=has_ctx,
            )
        )
    return out
