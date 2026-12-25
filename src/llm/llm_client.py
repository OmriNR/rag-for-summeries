from typing import Iterator
from llama_cpp_py import LlamaSyncClient

class LocalLLMClient:
    def __init__(self,
                 base_url: str = "http://localhost:8080/v1",
                 temperature: float = 0.2,
                 max_token: int = 1024):
        self.options = {"temperature": temperature, "max_token": max_token}
        self.llm = LlamaSyncClient(openai_base_url=base_url, model="local")

    def stream(self, messages: list[dict]) -> Iterator[str]:
        yield from self.llm.stream(messages, completions_kwargs=self.options)

    def generate(self, messages: list[dict]) -> str:
        return "".join(self.stream(messages))