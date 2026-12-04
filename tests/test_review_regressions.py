import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock

from policy_checker import NLIScores, Verdict, check
from policy_checker.__main__ import _print_results


class ReviewRegressionTests(unittest.TestCase):
    def test_descriptive_bounds_entail_weaker_bounds_in_the_same_units(self):
        for subject, first, second in (("Noise readings", 11, 34), ("Dispatch logs", 5, 12)):
            for policy_bound, claim_bound, expected in (
                (f"at most {first}", f"at most {second}", Verdict.SUPPORTED),
                (f"exactly {first}", f"at most {second}", Verdict.SUPPORTED),
                (f"at most {second}", f"at most {first}", Verdict.UNSUPPORTED),
                (f"exactly {second}", f"at most {first}", Verdict.CONTRADICTED),
                (f"at most {first}", f"exactly {second}", Verdict.CONTRADICTED),
            ):
                with self.subTest(subject=subject, policy_bound=policy_bound, claim_bound=claim_bound):
                    reference = f"{subject} are retained for {policy_bound} days."
                    claim = f"{subject} are retained for {claim_bound} days."
                    self.assertIs(check(reference, claim)[0].verdict, expected)

    def test_permission_to_exceed_a_cap_remains_contradicted(self):
        result = check(
            "Calibration logs may be stored for up to 8 days.",
            "Calibration logs may be stored for up to 19 days.",
        )[0]
        self.assertIs(result.verdict, Verdict.CONTRADICTED)

    def test_permission_cap_does_not_refute_a_looser_descriptive_bound(self):
        result = check(
            "Access codes may be kept for up to 8 days.",
            "Access codes are kept for at most 19 days.",
        )[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)

    def test_detached_condition_keeps_exact_span_in_all_modes(self):
        claim = "Campsite deposits are refundable."
        for separator, mode in (("   ", "lexical"), ("\n  ", "lexical"), ("\n  ", "hybrid"), ("   ", "semantic")):
            with self.subTest(separator=separator, mode=mode):
                passage = claim + separator + "Only if the campsite closes."
                scorer = Mock()
                scorer.score.side_effect = lambda pairs: [NLIScores(0.99, 0.005, 0.005)] * len(pairs)
                result = check(passage, claim, mode=mode, scorer=scorer)[0]
                self.assertIs(result.verdict, Verdict.UNSUPPORTED)
                self.assertEqual(result.evidence, passage)
                self.assertEqual(result.evidence_quotes[0].line, 1)
                if mode != "lexical":
                    scorer.score.assert_called_once_with([(passage, claim)])

    def test_questions_do_not_go_to_the_model_as_premises_or_claims(self):
        statement = "Cubicle keys may be collected at the desk."
        for reference, answer in (
            (statement[:-1] + "?", statement),
            ('"Cubicle keys may be collected at the desk?"', statement),
            (statement, statement[:-1] + "?"),
            ("The first fee is refundable. The second fee is non-refundable.",
             "The first fee is refundable and the second fee is non-refundable?"),
        ):
            for mode in ("semantic", "hybrid"):
                with self.subTest(reference=reference, answer=answer, mode=mode):
                    scorer = Mock()
                    scorer.score.side_effect = lambda pairs: [NLIScores(0.99, 0.005, 0.005)] * len(pairs)
                    results = check(reference, answer, mode=mode, scorer=scorer)
                    self.assertEqual([result.verdict for result in results], [Verdict.UNSUPPORTED])
                    scorer.score.assert_not_called()

    def test_unrelated_contradiction_score_is_reported_only_as_candidate(self):
        reference = "Loading permits are available to couriers."
        claim = "The skating rink opens on Saturdays."
        scorer = Mock()
        scorer.score.return_value = [NLIScores(0.005, 0.005, 0.99)]
        for mode in ("semantic", "hybrid"):
            with self.subTest(mode=mode):
                result = check(reference, claim, mode=mode, scorer=scorer)[0]
                self.assertIs(result.verdict, Verdict.UNSUPPORTED)
                self.assertIsNone(result.evidence)
                self.assertEqual(result.nli_evidence[0].quote.text, reference)
        with redirect_stdout(io.StringIO()) as output:
            _print_results(reference, claim, mode="semantic", scorer=scorer)
        self.assertIn("Evidence: (none)", output.getvalue())
        self.assertIn(f'Candidate (line 1): "{reference}"', output.getvalue())

    def test_neutral_unrelated_passage_is_not_presented_as_evidence(self):
        scorer = Mock()
        scorer.score.return_value = [NLIScores(0.04, 0.94, 0.02)]
        result = check("Garden plots are available.", "Salvage crews are on call.", mode="semantic", scorer=scorer)[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertIsNone(result.evidence)
        self.assertEqual(result.nli_evidence[0].scores.classification, "neutral")

    def test_detached_condition_for_unrelated_rule_is_only_a_candidate(self):
        scorer = Mock()
        scorer.score.return_value = [NLIScores(0.04, 0.94, 0.02)]
        reference = "Locker deposits are refundable.\nOnly with a return receipt."
        for mode in ("semantic", "hybrid"):
            with self.subTest(mode=mode):
                result = check(reference, "Garden plots are available.", mode=mode, scorer=scorer)[0]
                self.assertIs(result.verdict, Verdict.UNSUPPORTED)
                self.assertIsNone(result.evidence)
                self.assertEqual(result.nli_evidence[0].quote.text, reference)
