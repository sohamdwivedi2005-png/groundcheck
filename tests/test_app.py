import importlib.util
import json
import os
import unittest
from collections import Counter
from html import escape
from pathlib import Path
from unittest.mock import patch

import policy_checker
from policy_checker import Verdict
from policy_checker.nli import NLIError, RobertaNLI


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "optional Streamlit tests")
class WebDemoTests(unittest.TestCase):
    def open_app(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=100).run()
        self.assertFalse(app.exception)
        return app

    def assert_modes_match_backend(self, modes):
        import streamlit as st

        calls = []
        loads = []
        backend = policy_checker.check
        load = RobertaNLI.load

        def observe_check(reference, answer, **options):
            results = backend(reference, answer, **options)
            calls.append((reference, answer, options["mode"], results))
            return results

        def observe_load(model):
            if model._resources is None:
                loads.append(model)
            return load(model)

        st.cache_resource.clear()
        with (
            patch.object(policy_checker, "check", side_effect=observe_check),
            patch.object(RobertaNLI, "load", observe_load),
            patch.object(st, "download_button", wraps=st.download_button) as download,
        ):
            app = self.open_app()
            self.assertEqual(calls, [])
            self.assertEqual(loads, [])
            for mode in modes:
                with self.subTest(mode=mode):
                    app.selectbox(key="mode").select(mode).run()
                    app.button(key="evaluate_action").click().run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.error)
                    reference, answer, backend_mode, results = calls[-1]
                    self.assertEqual(backend_mode, mode)
                    self.assertEqual(reference, app.text_area(key="reference_text").value)
                    self.assertEqual(answer, app.text_area(key="answer_text").value)
                    report = json.loads(download.call_args.kwargs["data"])
                    self.assertEqual(report["mode"], mode)
                    self.assertEqual(report["total_claims"], len(results))
                    self.assertGreater(report["elapsed_seconds"], 0)
                    counts = Counter(result.verdict for result in results)
                    self.assertEqual(report["verdict_counts"], {v.value: counts[v] for v in Verdict})
                    self.assertEqual(report["support_rate"], counts[Verdict.SUPPORTED] / len(results))
                    markup = "\n".join(element.proto.body for element in app.get("html"))
                    for saved, result in zip(report["claims"], results, strict=True):
                        self.assertIn(escape(result.claim), markup)
                        self.assertIn(f">{result.verdict.value}</span>", markup)
                        self.assertEqual(saved["claim"], result.claim)
                        self.assertEqual(saved["verdict"], result.verdict.value)
                        self.assertEqual(saved["reason"], result.reason)
                        self.assertEqual(saved["evidence_quotes"], [vars(quote) for quote in result.evidence_quotes])
                        self.assertEqual(saved["deterministic_rules"], list(result.deterministic_rules))
                        self.assertEqual(
                            saved["nli_evidence"], [
                                {"quote": vars(item.quote), "scores": vars(item.scores),
                                 "classification": item.scores.classification}
                                for item in result.nli_evidence
                            ],
                        )
            self.assertEqual(len(calls), len(modes))
            self.assertEqual(len(loads), int(any(mode != "lexical" for mode in modes)))

    def test_lexical_display_and_download_match_backend(self):
        self.assert_modes_match_backend(["lexical"])

    def test_presets_reset_validation_and_editing_invalidate_results(self):
        app = self.open_app()
        app.button(key="evaluate_action").click().run()
        self.assertIn("report", app.session_state)
        app.text_area(key="answer_text").set_value("I edited the answer.").run()
        self.assertNotIn("report", app.session_state)
        self.assertIsNone(app.selectbox(key="preset").value)
        preset = next(option for option in app.selectbox(key="preset").options if option.startswith("Adversarial"))
        app.selectbox(key="preset").select(preset).run()
        self.assertIn("free battery pack", app.text_area(key="answer_text").value)
        app.button(key="reset_action").click().run()
        self.assertEqual([widget.value for widget in app.text_area], ["", ""])
        app.button(key="evaluate_action").click().run()
        self.assertIn("Enter both", app.error[0].value)

    def test_unavailable_model_shows_error_without_lexical_fallback(self):
        import streamlit as st

        st.cache_resource.clear()
        with (
            patch.object(RobertaNLI, "load", side_effect=NLIError("fixture failed")),
            patch.object(policy_checker, "check", wraps=policy_checker.check) as backend,
        ):
            app = self.open_app()
            app.selectbox(key="mode").select("semantic").run()
            app.button(key="evaluate_action").click().run()
            self.assertIn("Evaluation could not complete", app.error[0].value)
            self.assertNotIn("report", app.session_state)
            backend.assert_not_called()

    @unittest.skipUnless(os.environ.get("RUN_NLI_INTEGRATION") == "1", "optional CPU model integration test")
    def test_real_nli_modes_share_one_model_and_match_backend(self):
        with patch.dict(os.environ, {"GROUND_CHECK_OFFLINE": "1"}):
            self.assert_modes_match_backend(["semantic", "hybrid"])
