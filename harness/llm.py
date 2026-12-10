import os
import time
from typing import Protocol, Type, TypeVar
import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
]

DEFAULT_MODEL = os.getenv("INTENTGUARD_MODEL", FALLBACK_MODELS[0])


class LLMClient(Protocol):
    """Minimal protocol so harness components work with live Gemini or test mocks."""

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: str | None = None,
    ) -> T: ...

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str: ...


class GeminiLLMClient:
    """Thin wrapper around google-genai with transient retry and model fallback."""

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or pass api_key explicitly."
            )
        self.client = genai.Client(api_key=resolved_key)
        self.models = [model] + [m for m in FALLBACK_MODELS if m != model]

    def _call_with_fallback(self, fn_for_model):
        last_exc: Exception | None = None
        for model_name in self.models:
            for attempt in range(3):
                try:
                    return fn_for_model(model_name)
                except genai_errors.APIError as exc:
                    last_exc = exc
                    msg = str(exc)
                    if exc.code == 404 or (exc.code == 429 and "PerDay" in msg):
                        break
                    if exc.code in (429, 500, 503, 504) and attempt < 2:
                        time.sleep(1.2 * (2**attempt))
                        continue
                    # Exhausted retries or non-retryable on this model -> try next fallback model
                    if exc.code in (429, 500, 503, 504):
                        break
                    raise
                except (httpx.HTTPError, ConnectionError, TimeoutError) as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(1.2 * (2**attempt))
                        continue
                    break
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Gemini models available.")  # pragma: no cover

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: str | None = None,
    ) -> T:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.0,
            system_instruction=system_instruction,
        )
        response = self._call_with_fallback(
            lambda m: self.client.models.generate_content(
                model=m,
                contents=prompt,
                config=config,
            )
        )
        return response_schema.model_validate_json(response.text)

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str:
        config = types.GenerateContentConfig(
            temperature=0.1,
            system_instruction=system_instruction,
        )
        response = self._call_with_fallback(
            lambda m: self.client.models.generate_content(
                model=m,
                contents=prompt,
                config=config,
            )
        )
        return response.text or ""
