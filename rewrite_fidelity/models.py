"""Model construction, including a local transport with exact Ollama usage."""
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from lotus.models import LM
from lotus.types import LMOutput, LMStats


class OllamaLM(LM):
    def __init__(self, model, api_base="http://127.0.0.1:11434", num_ctx=16384, max_tokens=2048, transport_retries=1):
        if transport_retries < 0 or transport_retries > 3:
            raise ValueError("transport_retries must be between zero and three")
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self.kwargs = {"temperature": 0}
        self.stats = LMStats()
        self.request_log = []
        self.physical_calls = 0
        self.transport_retries = transport_retries

    def __call__(self, messages, **kwargs):
        outputs = []
        for message in messages:
            payload = {"model": self.model.split("/", 1)[1], "messages": message,
                       "stream": False, "keep_alive": "30m",
                       "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.max_tokens}}
            output_format = kwargs.get("response_format")
            if output_format:
                if output_format.get("type") != "json_schema":
                    raise ValueError("Local structured outputs require an explicit JSON schema")
                payload["format"] = output_format["json_schema"]["schema"]
            for attempt in range(self.transport_retries+1):
                trace = {"messages": message, "payload": payload, "transport_attempt": attempt}
                self.request_log.append(trace)
                self.physical_calls += 1
                request = Request(self.api_base + "/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"})
                try:
                    response = json.loads(urlopen(request, timeout=300).read())
                    break
                except (HTTPError, URLError, TimeoutError) as exc:
                    trace["error"] = repr(exc)
                    if isinstance(exc, HTTPError):
                        trace["http_status"] = exc.code
                        trace["error_body"] = exc.read().decode("utf-8", errors="replace")
                        transient = exc.code in (429, 500, 502, 503, 504)
                    else:
                        transient = True
                    if not transient or attempt == self.transport_retries:
                        raise
                    time.sleep(.25*(attempt+1))
            trace["response"] = response
            self.stats.physical_usage.prompt_tokens += response["prompt_eval_count"]
            self.stats.physical_usage.completion_tokens += response["eval_count"]
            if response.get("done_reason") == "length":
                raise ValueError("Ollama output reached the token limit; refusing a truncated decision")
            if response.get("prompt_eval_count", 0) >= self.num_ctx - self.max_tokens:
                raise ValueError("Prompt approaches context capacity; increase num_ctx before the experiment")
            raw = response["message"]["content"]
            if not raw.strip():
                raise ValueError("Ollama returned an empty completion")
            outputs.append(raw)
        return LMOutput(outputs=outputs)


def make_model(model, api_base="http://127.0.0.1:11434", num_ctx=16384, max_tokens=2048, transport_retries=1):
    if model.startswith(("ollama/", "ollama_chat/")):
        return OllamaLM(model, api_base, num_ctx, max_tokens, transport_retries)
    return LM(model=model, temperature=0, max_tokens=max_tokens, max_batch_size=1, num_retries=0)


def model_identity(model, api_base):
    if model.startswith(("ollama/", "ollama_chat/")):
        tags = json.loads(urlopen(api_base.rstrip("/") + "/api/tags", timeout=10).read())
        name = model.split("/", 1)[1]
        for entry in tags["models"]:
            if entry["name"] == name:
                version = json.loads(urlopen(api_base.rstrip("/") + "/api/version", timeout=10).read())
                return {"name": model, "digest": entry["digest"], "details": entry.get("details"), "server": version}
        raise ValueError(f"Model {name} is not installed in Ollama")
    return {"name": model, "provider_weights": "not exposed by remote provider"}
