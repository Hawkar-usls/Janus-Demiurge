"""Opt-in NVIDIA NIM inference candidate; never uses a local GPU.

Operator must verify trial eligibility and absence of automatic paid billing.
A local request cap is NOT a provider-side billing guarantee.
Only public/synthetic prompts are admitted at this stage.
"""
import json
import os
import urllib.request
import urllib.error

BASE = "https://integrate.api.nvidia.com/v1"
MODELS = frozenset({"meta/llama-3.1-8b-instruct", "openai/gpt-oss-20b",
                    "qwen/qwen2.5-coder-32b-instruct"})

class AdmissionError(RuntimeError):
    pass

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

class NvidiaPool:
    def __init__(self, *, request_limit=1, transport=None):
        if type(request_limit) is not int or not 1 <= request_limit <= 5:
            raise ValueError("request_limit must be 1..5")
        self.remaining = request_limit
        self.transport = transport or urllib.request.build_opener(NoRedirect()).open

    def _request(self, path, payload=None):
        if os.getenv("JANUS_NVIDIA_ENABLED") != "1":
            raise AdmissionError("provider disabled")
        if os.getenv("JANUS_NVIDIA_FREE_ONLY_VERIFIED") != "1":
            raise AdmissionError("operator must verify nonbillable account/endpoint")
        key = os.getenv("NVIDIA_API_KEY")
        if not key:
            raise AdmissionError("missing NVIDIA_API_KEY")
        if self.remaining <= 0:
            raise AdmissionError("session request budget exhausted")
        self.remaining -= 1
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(BASE + path, data=body,
            headers={"Authorization": "Bearer " + key,
                     "Content-Type": "application/json", "Accept": "application/json"})
        try:
            with self.transport(req, timeout=45) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise AdmissionError("oversized response")
            return json.loads(raw)
        except urllib.error.HTTPError as exc:
            raise AdmissionError("NVIDIA HTTP status " + str(exc.code)) from None
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            raise AdmissionError("NVIDIA transport or response error") from None

    def catalog(self):
        data = self._request("/models")
        return sorted({item["id"] for item in data["data"] if isinstance(item.get("id"), str)})

    def infer(self, model, prompt, *, public_synthetic=False, max_tokens=128):
        if public_synthetic is not True:
            raise AdmissionError("only public/synthetic input allowed")
        if model not in MODELS:
            raise AdmissionError("model not admitted")
        if not isinstance(prompt, str) or not 1 <= len(prompt) <= 4000:
            raise AdmissionError("prompt size outside policy")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 256:
            raise AdmissionError("token budget outside policy")
        result = self._request("/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": False})
        return {"provider": "nvidia", "model_requested": model,
                "model_reported": result.get("model"), "usage": result.get("usage"),
                "text": result["choices"][0]["message"]["content"],
                "provenance": "external_model_output_unverified"}
