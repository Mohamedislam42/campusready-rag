"""Pretrained LLM integration supporting Hugging Face Inference API and OpenAI-compatible APIs (Groq, Gemini, OpenAI)."""
import os
import time
import httpx


class LLMError(RuntimeError):
    """Raised when LLM initialization or generation fails."""


_OPENAI_COMPATIBLE_PROVIDERS = {
    "groq": {
        "env_key": "GROQ_API_KEY",
        "env_model": "GROQ_MODEL",
        "default_model": "qwen/qwen3.8-27b",
        "default_base_url": "https://api.groq.com/openai/v1",
    },
    "gemini": {
        "env_key": "GEMINI_API_KEY",
        "env_model": "GEMINI_MODEL",
        "default_model": "gemini-2.5-flash",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
    },
    "openai": {
        "env_key": "OPENAI_API_KEY",
        "env_model": "OPENAI_MODEL",
        "default_model": "gpt-4o-mini",
        "default_base_url": "https://api.openai.com/v1",
    },
}


def _clean_env(name: str) -> str | None:
    value = os.getenv(name)
    if not value:
        return None
    value = value.strip()
    if not value or value.endswith("_here"):
        return None
    return value


class HuggingFaceLLM:
    """Unified chat-completion LLM wrapper (Hugging Face Inference API, Groq, Gemini, or OpenAI)."""

    def __init__(self, model=None, token=None, provider=None):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
        self.model = model
        self.token = token
        self.base_url = None
        self.client = None

        if self.provider == "auto":
            self.provider = self._detect_provider()

        if self.provider in _OPENAI_COMPATIBLE_PROVIDERS:
            cfg = _OPENAI_COMPATIBLE_PROVIDERS[self.provider]
            self.token = self.token or _clean_env(cfg["env_key"])
            if not self.token:
                raise LLMError(
                    f"{cfg['env_key']} is missing. Add it to your .env file; see README.md."
                )
            self.model = (
                self.model
                or _clean_env(cfg["env_model"])
                or _clean_env("LLM_MODEL")
                or cfg["default_model"]
            )
            self.base_url = (_clean_env("OPENAI_BASE_URL") or cfg["default_base_url"]).rstrip("/")
        elif self.provider in {"hf", "huggingface"}:
            self.provider = "hf"
            self.token = self.token or _clean_env("HF_TOKEN")
            if not self.token:
                raise LLMError("HF_TOKEN is missing. Add it to your .env file; see README.md.")
            self.model = (
                self.model
                or _clean_env("HF_MODEL")
                or _clean_env("LLM_MODEL")
                or "meta-llama/Llama-3.1-8B-Instruct"
            )
            try:
                from huggingface_hub import InferenceClient

                self.client = InferenceClient(model=self.model, token=self.token)
            except Exception as exc:
                raise LLMError(f"Could not initialize Hugging Face client: {exc}") from exc
        else:
            raise LLMError(
                f"Unsupported LLM_PROVIDER '{self.provider}'. Use auto, hf, groq, gemini, or openai."
            )

    @staticmethod
    def _detect_provider() -> str:
        for name in ("groq", "gemini", "openai"):
            if _clean_env(_OPENAI_COMPATIBLE_PROVIDERS[name]["env_key"]):
                return name
        if _clean_env("HF_TOKEN"):
            return "hf"
        raise LLMError(
            "No API key found in .env. Set GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY, or HF_TOKEN."
        )

    @staticmethod
    def _build_messages(question: str, context: str | None):
        if context:
            system = (
                "You are CampusReady, a careful academic study-skills assistant. "
                "Answer using the supplied knowledge-base context. Do not invent facts. "
                "If the context does not contain the answer, say so clearly and suggest "
                "what information is missing. Give practical, concise steps."
            )
            user = f"KNOWLEDGE BASE CONTEXT:\n{context}\n\nQUESTION:\n{question}"
        else:
            system = (
                "You are a general academic study-skills assistant. Answer from general "
                "knowledge, do not claim to have consulted a knowledge base, and state "
                "uncertainty when appropriate."
            )
            user = question
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def generate(self, question, context=None, max_tokens=450, max_retries=5):
        messages = self._build_messages(question, context)
        for attempt in range(max_retries + 1):
            try:
                if self.provider == "hf":
                    response = self.client.chat_completion(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=0.2,
                    )
                    return response.choices[0].message.content.strip()

                resp = httpx.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.token}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": 0.2,
                    },
                    timeout=60.0,
                )
                if resp.status_code == 429 and attempt < max_retries:
                    retry_after = float(resp.headers.get("Retry-After", 10 * (attempt + 1)))
                    time.sleep(min(max(retry_after + 1.0, 2.0), 65.0))
                    continue
                resp.raise_for_status()
                payload = resp.json()
                return payload["choices"][0]["message"]["content"].strip()
            except httpx.TransportError as exc:
                if attempt < max_retries:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise LLMError(f"{self.provider.upper()} network error: {exc}") from exc
            except Exception as exc:
                message = str(exc)
                if "429" in message and attempt < max_retries:
                    time.sleep(5 * (attempt + 1))
                    continue
                if "401" in message or "403" in message:
                    raise LLMError(
                        f"{self.provider.upper()} authentication failed. Check your API key and model access."
                    ) from exc
                if "402" in message:
                    raise LLMError(
                        f"{self.provider.upper()} billing/credits limit reached (402 Payment Required). "
                        "Add credits or switch to another provider (e.g. GROQ_API_KEY or GEMINI_API_KEY) in .env."
                    ) from exc
                if "429" in message:
                    raise LLMError(
                        f"{self.provider.upper()} rate limit/quota reached. Wait or check your account limits."
                    ) from exc
                raise LLMError(f"{self.provider.upper()} request failed: {message}") from exc
