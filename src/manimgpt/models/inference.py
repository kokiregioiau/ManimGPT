import json
import time
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from typing import TYPE_CHECKING

from manimgpt.config import ManimGPTError

if TYPE_CHECKING:
    from manimgpt.models.loader import Backend


@contextmanager
def _request(backend: "Backend", route: str, payload: dict | None, timeout: float,
             accept_loading: bool = False):
    connection = HTTPConnection("127.0.0.1", backend.port, timeout=timeout)
    headers = {"Authorization": f"Bearer {backend.key}", "Content-Type": "application/json"}
    try:
        connection.request("GET" if payload is None else "POST", route,
                           body=None if payload is None else json.dumps(payload), headers=headers)
        with connection.getresponse() as response:
            if response.status != 200 and not (accept_loading and response.status == 503):
                detail = response.read(2048).decode("utf-8", errors="replace")
                raise ManimGPTError(f"llama.cpp {route} returned HTTP {response.status}: {detail}")
            yield response
    finally:
        connection.close()


def request_json(backend: "Backend", route: str, payload: dict | None = None, *,
                 timeout: float, accept_loading: bool = False) -> dict:
    with _request(backend, route, payload, timeout, accept_loading) as response:
        return json.load(response)


def complete(backend: "Backend", messages: list[dict[str, str]], label: str,
             extra: dict | None = None, on_fragment=None, *, max_tokens: int | None = None,
             fit_context: bool = False) -> tuple[str, dict]:
    """Stream one chat completion. ``extra`` adds request fields, such as per-request LoRA scales.

    ``on_fragment`` receives each streamed text fragment; raising ManimGPTError from it cancels the request.
    """
    settings = backend.settings
    budget = settings.max_tokens if max_tokens is None else max_tokens
    if type(budget) is not int or not 0 < budget <= settings.max_tokens:
        raise ManimGPTError("Invalid completion token budget")
    timeout = settings.request_timeout_seconds
    result = {"label": label, "status": "failed"}
    backend.report["requests"].append(result)
    started = time.perf_counter()
    backend.watch.begin(timeout)
    try:
        backend.policy.admit()
        chat = request_json(backend, "/apply-template", {"messages": messages}, timeout=timeout)
        tokens = request_json(backend, "/tokenize", {"content": chat["prompt"], "add_special": True,
                                                     "parse_special": True}, timeout=timeout)["tokens"]
        result["input_tokens"] = len(tokens)
        # Use the templated, tokenized prompt, including Manim guidance and special tokens.
        remaining = settings.context_tokens - len(tokens) - 1
        minimum = min(budget, 256) if fit_context else budget
        if remaining < minimum:
            raise ManimGPTError(f"Prompt uses {len(tokens)} of {settings.context_tokens} context tokens. "
                                f"At least {minimum} output tokens are needed. Shorten the input or choose more context.")
        effective_budget = min(budget, remaining)
        result.update(requested_max_tokens=budget, effective_max_tokens=effective_budget,
                      context_tokens=settings.context_tokens)
        payload = {"prompt": tokens, "n_predict": effective_budget, "seed": settings.seed,
                   "temperature": settings.temperature, "stream": True, "cache_prompt": False} | (extra or {})
        submitted = time.perf_counter()
        first_content = None
        fragments = []
        final = None
        with _request(backend, "/completion", payload, timeout) as response:
            for line in response:
                backend.watch.check()
                if not line.startswith(b"data:"):
                    continue
                event = line[5:].strip()
                if event == b"[DONE]":
                    break
                chunk = json.loads(event)
                if "error" in chunk:
                    raise ManimGPTError(f"llama.cpp completion failed: {chunk['error']}")
                if chunk.get("content"):
                    if first_content is None:
                        first_content = time.perf_counter()
                    fragments.append(chunk["content"])
                    if on_fragment is not None:
                        on_fragment(chunk["content"])
                if chunk.get("stop"):
                    final = chunk
        backend.watch.check()
        if final is None or not fragments:
            raise ManimGPTError("llama.cpp returned an incomplete or empty stream")
        timings = final["timings"]
        result.update(status="completed", completion_tokens=timings["predicted_n"],
                      tokens_per_second=timings["predicted_per_second"], backend_timings=timings,
                      first_token_seconds=first_content - started,
                      first_token_after_submit_seconds=first_content - submitted,
                      finish_reason=final.get("stop_type"), context_truncated=final.get("truncated"))
        return "".join(fragments), result
    except (ManimGPTError, OSError, HTTPException, ValueError, KeyError) as exc:
        result["error"] = backend.watch.reason or str(exc)
        raise ManimGPTError(result["error"]) from exc
    finally:
        result["seconds"] = time.perf_counter() - started
        result["memory"] = backend.watch.end()
