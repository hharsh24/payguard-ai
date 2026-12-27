"""The connection to the language model (Google Gemini).

This is the only file that knows which company's model is used. To switch to another one,
write a class with the same four methods: `respond`, `user_message`, `tool_results` and
the `name` attribute.

The key is read from the GEMINI_API_KEY environment variable or from a `.env` file in the
project folder. `.env` is in .gitignore, so it is never uploaded to GitHub.

On Gemini's free tier, Google may use what you send to improve its products. That is fine for
synthetic data. Never use this with real customer data.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from payguard.config import ROOT

DEFAULT_MODEL = "gemini-3.8-flash"
LIGHT_MODEL = "gemini-3.5-flash-lite"
KEY_NAME = "GEMINI_API_KEY"
KEY_PAGE = "https://aistudio.google.com/apikey"
MAX_TRIES = 4
MAX_WAIT = 60.0


class LLMError(Exception):
    """The model could not answer. The message is written for the person using the app."""


class LimitReached(LLMError):
    """The free limit is used up for now."""


@dataclass
class ToolRequest:
    """The model asks for one tool to be run."""

    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    text: str
    requests: list[ToolRequest]
    steps: list[dict]  # goes back into the history unchanged, as Gemini requires
    tokens_in: int = 0
    tokens_out: int = 0
    problem: str = field(default="")


def _setting(name: str) -> str:
    """An environment variable, or the same name in the .env file."""
    if os.environ.get(name, "").strip():
        return os.environ[name].strip()
    file = Path(os.environ.get("PAYGUARD_ENV_FILE", ROOT / ".env"))
    if not file.is_file():
        return ""
    # Notepad and PowerShell can save as UTF-16 or add an invisible mark at the start.
    raw = file.read_bytes()
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    for line in raw.decode(encoding, errors="ignore").splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and key.strip() == name:
            return value.strip().strip("\"'")
    return ""


def has_key() -> bool:
    return bool(_setting(KEY_NAME))


class Gemini:
    def __init__(self, model: str | None = None, base_url: str | None = None, sleep=time.sleep):
        key = _setting(KEY_NAME)
        if not key:
            raise LLMError(f"There is no Gemini key yet. Create one at {KEY_PAGE} and put it in "
                           f"the .env file as {KEY_NAME}=your-key")
        try:
            from google import genai
            from google.genai import types
        except ImportError as error:
            raise LLMError("The Gemini package is missing. Run: "
                           "python -m pip install -r requirements.txt") from error
        self.name = model or _setting("PAYGUARD_GEMINI_MODEL") or DEFAULT_MODEL
        self._sleep = sleep
        self._client = genai.Client(api_key=key, http_options=types.HttpOptions(
            base_url=base_url,
            timeout=120_000,  # milliseconds
            retry_options=types.HttpRetryOptions(attempts=1),  # retries are handled below
        ))

    # -- messages in Gemini's format ----------------------------------------

    @staticmethod
    def user_message(text: str) -> dict:
        return {"type": "user_input", "content": [{"type": "text", "text": text}]}

    @staticmethod
    def tool_results(results: list[tuple[ToolRequest, dict]]) -> list[dict]:
        return [{
            "type": "function_result",
            "name": request.name,
            "call_id": request.id,
            "result": [{"type": "text", "text": json.dumps(result, default=str)}],
        } for request, result in results]

    # -- the call -----------------------------------------------------------

    def respond(self, system: str, history: list[dict], tools: list[dict]) -> Reply:
        """Send the whole conversation and return the model's next move."""
        interaction = self._with_retries(lambda: self._client.interactions.create(
            model=self.name,
            store=False,  # keep the conversation here, not on Google's server
            system_instruction=system,
            input=history,
            tools=[{"type": "function", **tool} for tool in tools],
            generation_config={"thinking_level": "low"},
        ))
        steps = list(interaction.steps or [])
        usage = interaction.usage
        thoughts = (usage.total_thought_tokens or 0) if usage else 0
        finished = interaction.status in ("completed", "requires_action")
        return Reply(
            text=(interaction.output_text or "").strip(),
            requests=[ToolRequest(step.id, step.name, dict(step.arguments or {}))
                      for step in steps if step.type == "function_call"],
            steps=[step.model_dump() for step in steps],
            tokens_in=(usage.total_input_tokens or 0) if usage else 0,
            tokens_out=((usage.total_output_tokens or 0) if usage else 0) + thoughts,
            problem="" if finished else str(interaction.status),
        )

    def _with_retries(self, call):
        """Wait and try again when the service is busy. Explain everything else."""
        for attempt in range(1, MAX_TRIES + 1):
            try:
                return call()
            except Exception as error:
                status = getattr(error, "status_code", None)
                detail = str(error)
                if status == 429 and re.search(r"per.?day", detail, flags=re.IGNORECASE):
                    raise LimitReached(
                        f"Today's free limit for {self.name} is used up. It starts again at "
                        "midnight Pacific time.") from error
                if status in (429, 500, 502, 503, 504) and attempt < MAX_TRIES:
                    self._sleep(_wait_time(detail, attempt))
                    continue
                raise _explain(error, status, self.name) from error


def _wait_time(detail: str, attempt: int) -> float:
    asked = re.search(r"retryDelay\W+([\d.]+)s", detail)
    return min(float(asked[1]) + 1 if asked else 5.0 * 2 ** (attempt - 1), MAX_WAIT)


def _explain(error: Exception, status: int | None, model: str) -> LLMError:
    if status == 429:
        return LimitReached(f"The free limit for {model} is used up for now. Try again later.")
    if status in (401, 403) or (status == 400 and "api key" in str(error).lower()):
        return LLMError(f"Google did not accept the Gemini key. Check {KEY_NAME} in the .env file. "
                        "A new key can take about a minute to start working.")
    if status == 404:
        return LLMError(f"The model {model} was not found. Check PAYGUARD_GEMINI_MODEL.")
    if status in (500, 502, 503, 504):
        return LLMError(f"Gemini is very busy right now ({model}, error {status}). Try again in a few "
                        "minutes, or use a lighter model by adding this line to the .env file: "
                        f"PAYGUARD_GEMINI_MODEL={LIGHT_MODEL}")
    if status is None:
        return LLMError("Could not reach Gemini. Check your internet connection. "
                        f"({type(error).__name__})")
    return LLMError(f"Gemini returned an error ({status}): {str(error)[:300]}")
