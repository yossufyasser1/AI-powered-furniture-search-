from langchain_ollama import ChatOllama
import requests

from ...config.logs import logger
from ...config.settings import settings
from ..base_class import BaseLLMProvider, LLMResponse, EmbeddingResponse
import os

class OllamaProvider(BaseLLMProvider):
    def __init__(self, embed_model_name: str = "nomic-embed-text", model_name: str = "gpt-oss:20b", use_cloud: bool = False, api_key: str = None, **kwargs):
        super().__init__(embed_model_name=embed_model_name, model_name=model_name, api_key=api_key, **kwargs)

        self.use_cloud = use_cloud

        if use_cloud:
            self.host  = settings.CLOUD_URL
            self.api_key = settings.ollama_api_key

            if not self.api_key:
                raise ValueError("OLLAMA_API_KEY is required when using Ollama Cloud")

        else:
            self.host = settings.LOCAL_URL
            self.api_key = None

    def headers(self):
         return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def generateText(self, prompt: str, system_prompt=None, temperature: float = 0.2, max_tokens: int = 512) -> LLMResponse:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False
        }

        try:
            response = requests.post(f"{self.host}/api/generate", json=payload, headers=self.headers(), timeout=self.timeout)
            response.raise_for_status()

        except requests.RequestException:
            logger.exception("Ollama request failed: %s", self.host)
            raise

        data = response.json()

        return LLMResponse(
            content=data["response"].strip(),
            model=self.model_name,
            provider="ollama-cloud" if self.use_cloud else "ollama",
            raw=data
        )

    def embed(self, text: str) -> EmbeddingResponse:
        payload = {"model": self.model_name, "input": text}
        try:
            response = requests.post(f"{self.host}/api/embed", json=payload, headers=self.headers(), timeout=self.timeout)
            response.raise_for_status()

        except requests.RequestException:
            logger.exception("Ollama embed request failed: %s", self.host)
            raise

        data = response.json()

        return EmbeddingResponse(
            embedding=data["embeddings"][0],
            model=self.model_name,
            provider="ollama-cloud" if self.use_cloud else "ollama",
            raw=data
        )
    

    def is_available(self):
        try:
            response = requests.get(f"{self.host}/api/tags", headers=self.headers(), timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False


    def get_langchain_model(self, tools=None):
        llm = ChatOllama(
            model=self.model_name,
            base_url=self.host,
            headers=self.headers(),
            timeout=self.timeout,
        )

        if tools:
            llm = llm.bind_tools(tools)

        return llm