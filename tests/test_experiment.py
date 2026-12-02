import json
import io
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import pandas as pd
from lotus.types import LMOutput

from rewrite_fidelity.catalog import queries
from rewrite_fidelity.data import save_subset
from rewrite_fidelity.experiment import run_experiment, read_logs, control_gate
from rewrite_fidelity.metrics import validate_logs
from test_metrics import logs
from test_plans import ScriptedLM


class ConstantLM(ScriptedLM):
    def __init__(self):
        super().__init__([])

    def __call__(self, messages, **kwargs):
        self.messages.extend(messages)
        values = []
        for message in messages:
            text = message[-1]["content"]
            if "response_format" in kwargs:
                schema = kwargs["response_format"]["json_schema"]["schema"]
                value = json.dumps({rid: True for rid in schema["required"]})
            else:
                value = "True"
            values.append(value)
        self.stats.physical_usage.prompt_tokens += 10*len(messages)
        self.stats.physical_usage.completion_tokens += len(messages)
        return LMOutput(outputs=values)


class ExperimentTests(unittest.TestCase):
    def prepare(self, directory):
        frame = pd.DataFrame({"text": ["great", "great", "great", "great"],
                              "base_id": ["b0", "b0", "b1", "b1"]},
                             index=pd.Index(["r0", "r1", "r2", "r3"], name="row_id"))
        labels = pd.Series("POSITIVE", index=frame.index)
        for dataset in ("movie", "movie_join"):
            save_subset(directory, dataset, frame, labels, 4, 724, {"fixture": True})

    def test_harness_resume_and_end_to_end_analysis(self):
        from rewrite_fidelity.analysis import analyse
        with tempfile.TemporaryDirectory() as directory:
            data, output = Path(directory) / "data", Path(directory) / "output"
            self.prepare(data)
            models = []
            def factory(name):
                model = ConstantLM()
                models.append(model)
                return model
            kwargs = dict(data_dir=data, out_dir=output, query_ids=["movie_push_positive", "movie_batch_positive"],
                          models=["fake"], repeats=3, model_factory=factory, identities=[{"name": "fake"}], bootstrap=50)
            result = run_experiment(**kwargs)
            self.assertEqual(result["status"], "complete")
            d, runs = read_logs(output)
            validate_logs(d, runs)
            self.assertEqual((len(d), len(runs)), (48, 12))
            self.assertEqual(len(models[0].messages), runs.n_llm_calls.sum())
            self.assertEqual(json.loads((output / "controls.json").read_text())["status"], "passed")
            # No model is even constructed when all completed shards exist.
            run_experiment(**kwargs)
            self.assertEqual(len(models), 1)
            detailed, summary = analyse(output, n_bootstrap=50)
            self.assertEqual(len(detailed), 2)
            self.assertTrue(detailed.rewrite_effect.eq(0).all())
            self.assertTrue((output / "report.md").exists())
            self.assertTrue((output / "effect_vs_calls.png").exists())
            self.assertEqual(set(summary.breakdown), {"rule", "rule+condition_type", "rule+dataset", "rule+model"})
            with self.assertRaises(ValueError):
                run_experiment(**{**kwargs, "row_limit": 3})

    def test_control_gate_detects_injected_effect(self):
        d, runs = logs([[0]*20]*5, [[1]*20]*5)
        for frame in (d, runs):
            frame["query_id"] = "bio_01"
            frame["plan_id"] = frame.plan_id.replace({"original": "split", "rewrite": "reorder"})
        gate = control_gate(d, runs, [queries()["bio_01"]], bootstrap=100)
        self.assertEqual(gate["status"], "failed")

    def test_failure_persists_trace_and_no_completed_run(self):
        class BrokenLM(ConstantLM):
            def __call__(self, messages, **kwargs):
                return LMOutput(outputs=["MALFORMED"]*len(messages))
        with tempfile.TemporaryDirectory() as directory:
            data, out = Path(directory) / "data", Path(directory) / "output"
            self.prepare(data)
            with self.assertRaises(ValueError):
                run_experiment(data, out, ["movie_batch_positive"], ["fake"], 3,
                               model_factory=lambda name: BrokenLM(), identities=[{"name": "fake"}])
            self.assertEqual(len(list((out / "errors").glob("*.json"))), 1)
            self.assertFalse((out / "completion.json").exists())
            self.assertEqual(len(read_logs(out)[1]), 0)

    def test_failed_gate_prevents_experimental_plan_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            data, out = Path(directory) / "data", Path(directory) / "output"
            self.prepare(data)
            with patch("rewrite_fidelity.experiment.control_gate", return_value={"status": "failed", "checks": []}):
                result = run_experiment(data, out, ["movie_push_positive", "movie_batch_positive"], ["fake"], 3,
                                        model_factory=lambda name: ConstantLM(), identities=[{"name": "fake"}])
            self.assertEqual(result["status"], "failed")
            _, runs = read_logs(out)
            self.assertEqual(set(runs.plan_id), {"pushdown_orig", "pushdown"})
            self.assertEqual(len(runs), 6)
            self.assertFalse((out / "completion.json").exists())

    def test_compatible_import_and_changed_plan_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            data, old, new = [Path(directory)/part for part in ("data", "old", "new")]
            self.prepare(data)
            arguments = dict(data_dir=data, query_ids=["movie_batch_positive"], models=["fake"], repeats=3,
                             model_factory=lambda name: ConstantLM(), identities=[{"name":"fake"}])
            run_experiment(out_dir=old, **arguments)
            def forbidden(name):
                raise AssertionError("Import must not issue model requests")
            result = run_experiment(out_dir=new, seed_from=old, **{**arguments, "model_factory":forbidden})
            self.assertEqual(result["n_runs"], 6)
            metadata = json.loads((old/"experiment.json").read_text())
            metadata["code_sha256"]["plans.py"] = "different"
            (old/"experiment.json").write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                run_experiment(out_dir=Path(directory)/"invalid", seed_from=old, **arguments)

    def test_continue_on_error_records_partial_status(self):
        class BrokenLM(ConstantLM):
            def __call__(self, messages, **kwargs):
                return LMOutput(outputs=["MALFORMED"]*len(messages))
        with tempfile.TemporaryDirectory() as directory:
            data, out = Path(directory)/"data", Path(directory)/"out"
            self.prepare(data)
            result = run_experiment(data, out, ["movie_batch_positive"], ["fake"], 3,
                                    model_factory=lambda name: BrokenLM(), identities=[{"name":"fake"}],
                                    continue_on_error=True)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["n_runs"], 0)
            self.assertEqual(len(list((out/"errors").glob("*.json"))), 6)

    def test_retry_overhead_in_cost_ledger(self):
        from rewrite_fidelity.models import OllamaLM
        from rewrite_fidelity.analysis import analyse
        with tempfile.TemporaryDirectory() as directory:
            data, out = Path(directory)/"data", Path(directory)/"out"
            self.prepare(data)
            attempt = [0]
            def respond(request, **kwargs):
                attempt[0] += 1
                if attempt[0] == 1:
                    raise HTTPError("http://local", 500, "busy", {}, io.BytesIO(b"busy"))
                payload = json.loads(request.data)
                content = json.dumps({rid: True for rid in payload["format"]["required"]}) if "format" in payload else "True"
                return io.BytesIO(json.dumps({"message":{"content":content}, "prompt_eval_count":10,
                                             "eval_count":1,"done_reason":"stop"}).encode())
            with patch("rewrite_fidelity.models.urlopen", side_effect=respond), patch("rewrite_fidelity.models.time.sleep"):
                run_experiment(data, out, ["movie_batch_positive"], ["ollama_chat/mock"], 3,
                               model_factory=lambda name: OllamaLM(name), identities=[{"name":"mock"}])
            analyse(out, n_bootstrap=20)
            costs = pd.read_csv(out/"costs.csv")
            self.assertEqual(costs.total_calls_observed.sum(), 16)
            self.assertEqual(costs.transport_retry_requests.sum(), 1)
            self.assertEqual(costs.requests_with_unknown_usage.sum(), 1)
