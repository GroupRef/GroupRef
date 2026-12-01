from pathlib import Path
import json
import os
import urllib.error
import urllib.request

_config = {}


class APIError(RuntimeError):
    pass


def configure(config):
    _config.clear()
    _config.update(config)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def chat(
    model,
    messages,
    temperature=0,
    max_tokens=6000,
    max_attempts=1,
    record_dir=None,
    response_format=None,
):
    url, key = os.environ.get("EVAL_API_URL"), os.environ.get("EVAL_API_KEY")
    if not url or not key:
        raise APIError("Set EVAL_API_URL and EVAL_API_KEY")
    if not url.startswith("https://"):
        raise APIError("An HTTPS endpoint is required")
    payload = dict(
        model=model,
        messages=messages,
        max_completion_tokens=max_tokens,
        reasoning_effort=_config.get("reasoning_effort", "low"),
        stream=False,
    )
    if response_format is not None:
        payload["response_format"] = response_format
    out = Path(record_dir) if record_dir else None

    def save(name, value):
        if out:
            out.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))

    save("http_1_request.json", payload)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    try:
        with urllib.request.build_opener(NoRedirect()).open(
            req, timeout=_config.get("timeout_seconds", 240)
        ) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        save("http_1_error.json", {"status": error.code})
        raise APIError("HTTP status " + str(error.code)) from None
    except (urllib.error.URLError, TimeoutError):
        raise APIError("Transport failed or timed out") from None
    returned = data.get("model", "")
    if returned != model and not returned.startswith(model + "-"):
        raise APIError("Response model does not match requested model")
    choice = data.get("choices", [{}])[0]
    if choice.get("message", {}).get("refusal"):
        save("refusal.json", {"status": "provider_refusal"})
        raise APIError("Provider refusal; no numerical score")
    if choice.get("finish_reason") != "stop":
        raise APIError("Incomplete response")
    raw = choice.get("message", {}).get("content")
    if not isinstance(raw, str):
        raise APIError("Missing response content")
    try:
        json.loads(raw)
    except ValueError:
        raise APIError("Response is not JSON") from None
    save("http_1_response.json", data)
    return raw, data.get("usage", {}).get("total_tokens", 0), data.get("id")
