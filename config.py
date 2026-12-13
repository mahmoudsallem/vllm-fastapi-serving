from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_id: str = "Qwen/Qwen2.5-7B-Instruct"   # any HF model id
    vllm_base_url: str = "http://vllm:8000"
    api_keys: set[str] = {"dev-key"}              # override via API_KEYS env (JSON list)
    max_concurrency: int = 32
    request_timeout_s: float = 120.0

    class Config:
        env_file = ".env"


settings = Settings()
