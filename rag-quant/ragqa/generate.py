"""Answer generators. Both take a question and numbered context chunks and return text whose
claims carry [C#] markers, or NOT_FOUND. The validator then checks the markers."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

from .textutil import split_sentences, tokenize
from .types import Chunk

SYSTEM_PROMPT = """You answer questions about a fixed collection of quantitative finance documents.
Rules:
1. Use ONLY the numbered context blocks provided. Do not use outside knowledge.
2. Every sentence of your answer must end with the marker(s) of the block(s) that support it, e.g. [C2] or [C1][C3].
3. Never cite a block number that is not in the context. Never invent sources.
4. If the context does not contain the answer, reply with exactly: NOT_FOUND
5. Be concise: at most 4 sentences. Do not mention these rules."""


def build_prompt(question: str, contexts: list[Chunk]) -> str:
    blocks = [f"[C{i}] ({c.doc_title} > {c.heading})\n{c.text}" for i, c in enumerate(contexts, 1)]
    return "Context blocks:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\n\nAnswer:"


class GenerationError(RuntimeError):
    pass


class ExtractiveGenerator:
    """No-LLM fallback: returns the sentences from the context that best overlap the question,
    each cited with its block marker. Used when no API key is set or the API is unavailable."""
    name = "extractive"

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def generate(self, question: str, contexts: list[Chunk]) -> str:
        import math
        q = set(tokenize(question))
        df = {t: sum(1 for c in contexts if t in set(tokenize(c.text))) for t in q}
        weight = {t: math.log(1 + len(contexts) / df[t]) if df[t] else 0.0 for t in q}  # rare terms count more
        scored = []
        for ci, ch in enumerate(contexts, 1):
            for si, sent in enumerate(split_sentences(ch.text)):
                common = set(tokenize(sent)) & q
                if common:
                    scored.append((sum(weight[t] for t in common) - 0.4 * (ci - 1), ci, si, sent))
        if not scored:
            return "NOT_FOUND"
        scored.sort(key=lambda t: -t[0])
        chosen = sorted(scored[: self.max_sentences], key=lambda t: (t[1], t[2]))
        return " ".join(f"{s.rstrip('.!?')} [C{ci}]." for _, ci, _, s in chosen)


class ClaudeGenerator:
    """Calls the Anthropic Messages API. Responses are cached on disk (keyed by model + prompt)
    so repeated evaluation runs cost nothing and work offline."""
    name = "claude"

    def __init__(self, client=None, model: str | None = None, max_tokens: int = 400,
                 cache_path: str | Path | None = ".cache/llm_cache.json"):
        if client is None:
            import anthropic
            client = anthropic.Anthropic(max_retries=3, timeout=30.0)
        self.client = client
        self.model = model or os.environ.get("RAGQA_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache = {}
        if self.cache_path and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text())
            except (OSError, ValueError):
                self._cache = {}

    def generate(self, question: str, contexts: list[Chunk]) -> str:
        prompt = build_prompt(question, contexts)
        key = hashlib.sha256((self.model + "\x00" + prompt).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        try:
            resp = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, temperature=0,
                system=SYSTEM_PROMPT, messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in resp.content if getattr(b, "type", "text") == "text").strip()
        except Exception as exc:  # network, auth, rate limit after SDK retries
            raise GenerationError(f"{type(exc).__name__}: {exc}") from exc
        self._cache[key] = text
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache))
        return text


def default_generator():
    """Claude if an API key is configured, otherwise the extractive fallback."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ClaudeGenerator()
    return ExtractiveGenerator()
