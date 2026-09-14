from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_api_key: str

    LOCAL_URL: str = "http://localhost:11434"
    CLOUD_URL: str = "https://ollama.com"

    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333

    COHERE_API_KEY: str

    class Config:
        env_file = ".env"


settings = Settings()