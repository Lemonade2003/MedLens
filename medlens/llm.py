"""OpenAI-compatible HTTPS client. No built-in endpoint or credentials."""

import os
from contextlib import contextmanager
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values
from langchain_openai import ChatOpenAI
from langsmith import tracing_context

from medlens.loading.base import ROOT


class ConfigurationError(ValueError):
    """Configuration is incomplete. Never include user-provided values in the error."""


def _file():
    return dotenv_values(ROOT / ".env", interpolate=False)


def _name(variable: str) -> str:
    # Distinct placeholders keep offline scoring roles separate without sending requests.
    value = os.environ.get(variable)
    if value is None:
        value = _file().get(variable)
    return (value or "").strip() or f"<unset:{variable}>"


MODEL = _name("MEDLENS_MODEL")
QWEN = _name("MEDLENS_QWEN_MODEL")
GLM = _name("MEDLENS_GLM_MODEL")


def credentials(model: str | None = None) -> tuple[str, str]:
    """Use both settings from one source, never pair a new URL with an unrelated key."""
    fields = ("MEDLENS_BASE_URL", "MEDLENS_API_KEY")
    config = os.environ if any(k in os.environ for k in fields) else _file()
    base, key = ((config.get(k) or "").strip() for k in fields)
    base = base.rstrip("/")
    try:
        url = urlsplit(base)
        valid = (
            url.scheme == "https"
            and bool(url.hostname)
            and url.port != 0
            and url.username is None
            and url.password is None
            and not any(c in base for c in "\\?#")
            and not any(c.isspace() or ord(c) < 32 for c in base)
        )
    except ValueError:
        valid = False
    if not valid or not key or any(c.isspace() for c in key):
        raise ConfigurationError("请在同一配置来源设置 HTTPS 地址 MEDLENS_BASE_URL 和 MEDLENS_API_KEY。")
    selected = MODEL if model is None else model
    if not selected or selected.startswith("<unset:"):
        raise ConfigurationError("请先设置对应的生成或评测模型名称。")
    return base, key


@contextmanager
def chat(*, max_tokens: int = 1024, timeout: float = 60.0):
    """Use the explicit chat endpoint without tracing, redirects or automatic retries."""
    base, key = credentials()
    with (
        tracing_context(enabled=False),
        httpx.Client(
            trust_env=False, follow_redirects=False, timeout=httpx.Timeout(timeout, connect=6.0)
        ) as client,
    ):
        yield ChatOpenAI(
            model=MODEL,
            api_key=key,
            base_url=base,
            temperature=0,
            max_retries=0,
            timeout=timeout,
            http_socket_options=(),
            http_client=client,
            openai_proxy=None,
            use_responses_api=False,
            extra_body={"max_tokens": max_tokens},
        )
