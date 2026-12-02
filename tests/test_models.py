import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from rewrite_fidelity.models import OllamaLM
from rewrite_fidelity.plans import Plan
from rewrite_fidelity.catalog import queries
from test_plans import rows


class OllamaTests(unittest.TestCase):
    def response(self, **changes):
        value = {"message": {"content": "True"}, "prompt_eval_count": 12,
                 "eval_count": 3, "done_reason": "stop"}
        value.update(changes)
        return io.BytesIO(json.dumps(value).encode())

    def test_fresh_requests_and_exact_usage(self):
        model = OllamaLM("ollama_chat/local-test")
        with patch("rewrite_fidelity.models.urlopen", side_effect=[self.response(), self.response()]) as request:
            messages = [[{"role": "user", "content": "Test"}]]
            self.assertEqual(model(messages).outputs, ["True"])
            self.assertEqual(model(messages).outputs, ["True"])
            self.assertEqual(request.call_count, 2)
            payload = json.loads(request.call_args.args[0].data)
            self.assertEqual(payload["options"]["temperature"], 0)
            self.assertFalse(payload["stream"])
            self.assertEqual((model.stats.physical_usage.prompt_tokens,
                              model.stats.physical_usage.completion_tokens), (24, 6))

    def test_truncated_and_empty_completions_rejected(self):
        for value in ({"done_reason": "length"}, {"message": {"content": ""}}, {"prompt_eval_count": 16384}):
            with self.subTest(value=value), patch("rewrite_fidelity.models.urlopen", return_value=self.response(**value)):
                model = OllamaLM("ollama_chat/local-test")
                with self.assertRaises(ValueError):
                    model([[{"role": "user", "content": "Test"}]])
                self.assertEqual(len(model.request_log), 1)

    def test_transport_error_does_not_retry(self):
        model = OllamaLM("ollama_chat/local-test", transport_retries=0)
        with patch("rewrite_fidelity.models.urlopen", side_effect=TimeoutError("test")) as request:
            with self.assertRaises(TimeoutError):
                model([[{"role": "user", "content": "Test"}]])
            self.assertEqual(request.call_count, 1)

    def test_schema_reaches_ollama_format(self):
        schema = {"type": "object", "properties": {"r0": {"type": "boolean"}}, "required": ["r0"], "additionalProperties": False}
        model = OllamaLM("ollama_chat/local-test")
        with patch("rewrite_fidelity.models.urlopen", return_value=self.response(message={"content":'{"r0":true}'})) as request:
            model([[{"role":"user","content":"test"}]], response_format={"type":"json_schema","json_schema":{"schema":schema}})
            self.assertEqual(json.loads(request.call_args.args[0].data)["format"], schema)

    def test_retry_counts_include_every_submitted_request(self):
        failure = HTTPError("http://local", 500, "busy", {}, io.BytesIO(b"busy"))
        model = OllamaLM("ollama_chat/local-test", transport_retries=1)
        with patch("rewrite_fidelity.models.urlopen", side_effect=[failure, self.response()]), patch("rewrite_fidelity.models.time.sleep"):
            result = Plan(queries()["bio_01"], "original")(rows(1), model)
        self.assertEqual(result.n_llm_calls, 2)
        self.assertEqual(len(model.request_log), 2)
        self.assertEqual(model.request_log[0]["http_status"], 500)
        self.assertEqual(model.request_log[1]["transport_attempt"], 1)
        self.assertEqual((result.input_tokens, result.output_tokens), (12, 3))

    def test_validation_errors_never_retry_and_usage_is_retained(self):
        model = OllamaLM("ollama_chat/local-test", transport_retries=1)
        with patch("rewrite_fidelity.models.urlopen", return_value=self.response(done_reason="length")) as request:
            with self.assertRaises(ValueError):
                model([[{"role":"user","content":"test"}]])
            self.assertEqual(request.call_count, 1)
            self.assertEqual(model.stats.physical_usage.completion_tokens, 3)
        failure = HTTPError("http://local", 401, "denied", {}, io.BytesIO(b"denied"))
        with patch("rewrite_fidelity.models.urlopen", side_effect=failure) as request:
            with self.assertRaises(HTTPError):
                model([[{"role":"user","content":"test"}]])
            self.assertEqual(request.call_count, 1)
