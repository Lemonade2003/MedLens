"""JSON-only API requests. Cache validated responses, never credentials or request bodies."""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from medlens.llm import GLM, MODEL, QWEN, credentials
from medlens.loading.base import encode, read_json, require, sha

from .files import OUT, save


def ask(model, system, content, validate, *, stage, tokens=2048, retries=4, cache_root=OUT):
    require(model in {MODEL, GLM, QWEN}, "Unsupported API model")
    payload = {
        "model": model,
        "temperature": 0,
        "stream": False,
        "max_tokens": tokens,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
    }
    if model in {GLM, QWEN} and stage != "calibration":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    key = sha(encode(payload).encode())
    path = cache_root / "work" / stage / (key + ".json")
    if path.is_file():
        return validate(read_json(path)["response"])
    base, secret = credentials(model)
    attempts = []
    with httpx.Client(
        timeout=httpx.Timeout(150.0, connect=8.0), trust_env=False, follow_redirects=False
    ) as c:
        for attempt in range(retries):
            start = time.monotonic()
            status = "connection"
            try:
                result = c.post(
                    base + "/chat/completions",
                    json=payload,
                    headers={"Authorization": "Bearer " + secret},
                )
                status = str(result.status_code)
                if result.status_code in {400, 401, 403, 404, 413, 422}:
                    raise RuntimeError("API HTTP " + status)
                result.raise_for_status()
                data = result.json()
                choice = data["choices"][0]
                status = choice.get("finish_reason")
                require(status == "stop", "Incomplete output")
                raw = choice["message"]["content"].strip()
                if raw.startswith("```"):
                    raw = raw.partition("\n")[2].rsplit("```", 1)[0]
                obj = json.loads(raw)
                value = validate(obj)
            except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError, AttributeError) as exc:
                attempts.append({"status": status, "error": type(exc).__name__})
                if attempt + 1 == retries:
                    raise RuntimeError(f"{model}: {attempts}") from None
                time.sleep(6 * (attempt + 1) if status == "429" else 1.5)
                continue
            save(
                path,
                {
                    "model": model,
                    "request_sha256": key,
                    "response": obj,
                    "seconds": round(time.monotonic() - start, 2),
                    "retries": attempts,
                },
            )
            return value
    raise RuntimeError("Request failed")


def parallel(items, fn, *, workers=3):
    values = [None] * len(items)
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        indices = {pool.submit(fn, item): i for i, item in enumerate(items)}
        for n, task in enumerate(as_completed(indices), 1):
            i = indices[task]
            exc = task.exception()
            if exc is None:
                values[i] = task.result()
            else:
                message = str(exc)[:200] if isinstance(exc, RuntimeError) else type(exc).__name__
                print("Failure", i + 1, message, flush=True)
                failed.append(i + 1)
            if n % 5 == 0 or n == len(items):
                print(f"{n}/{len(items)} processed", flush=True)
    require(not failed, f"Retry failed tasks {failed} by running the same stage again.")
    return values
