from pathlib import Path
import unittest
from unittest.mock import patch

from rewrite_fidelity.__main__ import main


class CLITests(unittest.TestCase):
    def test_full_catalog_defaults_to_new_sample_two_models_and_support_gate(self):
        with patch("sys.argv", ["rewrite_fidelity", "run", "--out", "unused-output"]), \
             patch("rewrite_fidelity.experiment.run_experiment", return_value={"status":"complete"}) as run:
            main()
        self.assertEqual(len(run.call_args.args[2]), 20)
        self.assertEqual(len(run.call_args.args[3]), 2)
        self.assertEqual(Path(run.call_args.args[0]).name, "study-v2")
        self.assertTrue(run.call_args.kwargs["require_ready"])
