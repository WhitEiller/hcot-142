import os

import httpx
from openai import OpenAI


OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://10.4.177.69:11434/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "qwen3.8:latest")
OPENAI_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "120"))
OPENAI_TRUST_ENV = os.getenv("OPENAI_TRUST_ENV", "false").lower() in {"1", "true", "yes"}

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
    timeout=OPENAI_TIMEOUT,
    http_client=httpx.Client(timeout=OPENAI_TIMEOUT, trust_env=OPENAI_TRUST_ENV),
)
