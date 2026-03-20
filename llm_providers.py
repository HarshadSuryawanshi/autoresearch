"""LLM provider abstraction for autoresearch.

Supports:
- local_hf: local open-source model via transformers (default for Colab free tier)
- openai_compatible: any OpenAI-compatible API endpoint (optional key-based fallback)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Protocol


class LLMProvider(Protocol):
    def generate(self, prompt: str) -> str: ...


@dataclass
class ProviderConfig:
    provider: str = os.getenv("AUTORESEARCH_PROVIDER", "local_hf")
    model: str = os.getenv("AUTORESEARCH_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
    max_new_tokens: int = int(os.getenv("AUTORESEARCH_MAX_NEW_TOKENS", "4096"))
    temperature: float = float(os.getenv("AUTORESEARCH_TEMPERATURE", "0.2"))


class LocalHFProvider:
    def __init__(self, cfg: ProviderConfig):
        from transformers import pipeline

        self.pipe = pipeline(
            "text-generation",
            model=cfg.model,
            torch_dtype="auto",
            device_map="auto",
        )
        self.cfg = cfg

    def generate(self, prompt: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert ML research engineer. "
                    "Return strict JSON only with keys: description, train_py."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        out = self.pipe(
            messages,
            max_new_tokens=self.cfg.max_new_tokens,
            temperature=self.cfg.temperature,
            do_sample=self.cfg.temperature > 0,
        )
        text = out[0]["generated_text"][-1]["content"]
        return text


class OpenAICompatibleProvider:
    def __init__(self, cfg: ProviderConfig):
        from openai import OpenAI

        base_url = os.getenv("AUTORESEARCH_BASE_URL", "https://openrouter.ai/api/v1")
        api_key = os.getenv("AUTORESEARCH_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing API key. Set AUTORESEARCH_API_KEY or OPENAI_API_KEY")
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.cfg = cfg

    def generate(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.cfg.model,
            temperature=self.cfg.temperature,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert ML research engineer. Return strict JSON with keys: description, train_py.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.cfg.max_new_tokens,
        )
        return resp.choices[0].message.content or ""


def build_provider() -> LLMProvider:
    cfg = ProviderConfig()
    if cfg.provider == "local_hf":
        return LocalHFProvider(cfg)
    if cfg.provider == "openai_compatible":
        return OpenAICompatibleProvider(cfg)
    raise ValueError(f"Unknown AUTORESEARCH_PROVIDER={cfg.provider}")


def parse_json_response(text: str) -> dict:
    """Parse strict-or-near-strict JSON from model output."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n", "", text)
        text = re.sub(r"\n```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))
