import os
from typing import Iterator

from llama_cpp_py import LlamaSyncClient


class LocalLLMClient:
    def __init__(self, base_url: str | None = None, temperature: float = 0.2, max_tokens: int = 1024):
        base_url = base_url or os.getenv("LLM_URL", "http://localhost:8080/v1")
        self.options = {"temperature": temperature, "max_tokens": max_tokens}
        self.llm = LlamaSyncClient(openai_base_url=base_url, model="local")

    def stream(self, messages: list[dict]) -> Iterator[str]:
        yield from self.llm.stream(messages, completions_kwargs=self.options)

    def generate(self, messages: list[dict]) -> str:
        return "".join(self.stream(messages))
