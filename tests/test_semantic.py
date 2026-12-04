import os
import unittest
from unittest.mock import Mock, patch

from policy_checker import NLIScores, Verdict, check
from policy_checker.nli import BASE_MODEL, NLIError, RobertaNLI, label_indices
from policy_checker.retrieval import reference_clauses, semantic_candidates


ENTAILS = NLIScores(entailment=0.96, neutral=0.02, contradiction=0.02)
CONTRADICTS = NLIScores(entailment=0.02, neutral=0.02, contradiction=0.96)
NEUTRAL = NLIScores(entailment=0.03, neutral=0.94, contradiction=0.03)


class SemanticTests(unittest.TestCase):
    def test_validates_named_labels_with_arbitrary_order(self):
        self.assertEqual(
            label_indices({"0": "Neutral", "1": "CONTRADICTION", "2": " entailment "}),
            {"neutral": 0, "contradiction": 1, "entailment": 2},
        )
        with self.assertRaises(NLIError):
            label_indices({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})
        with self.assertRaises(NLIError):
            label_indices({0: "entailment", "0": "contradiction", 1: "neutral"})

    def test_lexical_path_never_loads_the_model(self):
        scorer = Mock()
        result = check("Members may borrow games.", "Members may borrow games.", scorer=scorer)[0]
        self.assertIs(result.verdict, Verdict.SUPPORTED)
        scorer.score.assert_not_called()

    def test_load_is_lazy_and_empty_semantic_inputs_do_not_infer(self):
        model = RobertaNLI()
        with patch.object(model, "load", side_effect=AssertionError("model loaded")):
            self.assertEqual(model.score([]), [])
            self.assertEqual(check("A policy.", "", mode="semantic", scorer=model), [])
            self.assertIs(check("", "A claim.", mode="hybrid", scorer=model)[0].verdict, Verdict.UNSUPPORTED)

    def test_short_reference_checks_low_overlap_pairs_in_one_ordered_batch(self):
        premise = "Children travel free.\nThe office closes early."
        answer = "Kids ride at no charge.\nThe office locks its doors."
        scorer = Mock()
        scorer.score.return_value = [ENTAILS, NEUTRAL, NEUTRAL, ENTAILS]
        results = check(premise, answer, mode="semantic", scorer=scorer)
        scorer.score.assert_called_once_with([
            ("Children travel free.", "Kids ride at no charge."),
            ("The office closes early.", "Kids ride at no charge."),
            ("Children travel free.", "The office locks its doors."),
            ("The office closes early.", "The office locks its doors."),
        ])
        self.assertEqual([result.verdict for result in results], [Verdict.SUPPORTED, Verdict.SUPPORTED])
        self.assertEqual(results[1].nli_evidence[0].quote.line, 2)

    def test_thresholds_and_winning_class(self):
        scorer = Mock()
        for scores, label, threshold, expected in (
            (NLIScores(0.90, 0.08, 0.02), "entailment", 0.90, Verdict.SUPPORTED),
            (NLIScores(0.90, 0.08, 0.02), "entailment", 0.91, Verdict.UNSUPPORTED),
            (NLIScores(0.02, 0.08, 0.90), "contradiction", 0.90, Verdict.CONTRADICTED),
            (NLIScores(0.02, 0.08, 0.90), "contradiction", 0.91, Verdict.UNSUPPORTED),
            (NLIScores(0.44, 0.45, 0.11), "neutral", 0.40, Verdict.UNSUPPORTED),
            (NLIScores(0.45, 0.10, 0.45), "neutral", 0.40, Verdict.UNSUPPORTED),
        ):
            with self.subTest(scores=scores, threshold=threshold):
                scorer.score.return_value = [scores]
                result = check(
                    "Members may borrow games.", "Members may borrow games.", mode="semantic", scorer=scorer,
                    entailment_threshold=threshold, contradiction_threshold=threshold,
                )[0]
                self.assertIs(result.verdict, expected)
                self.assertEqual(result.nli_evidence[0].scores.classification, label)
        with self.assertRaises(ValueError):
            check("", "", mode="hybrid", entailment_threshold=0)

    def test_conflicting_passages_return_unsupported_and_both_quotes(self):
        scorer = Mock()
        scorer.score.return_value = [ENTAILS, CONTRADICTS]
        result = check(
            "Members may borrow games.\nMembers must not borrow games.",
            "Members may borrow games.", mode="semantic", scorer=scorer,
        )[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertEqual([item.quote.line for item in result.nli_evidence], [1, 2])
        self.assertEqual(len(result.evidence_quotes), 2)

    def test_hybrid_preserves_deterministic_conflict_when_model_prefers_one_passage(self):
        scorer = Mock()
        scorer.score.return_value = [ENTAILS, NEUTRAL]
        result = check(
            "The deposit is refundable.\nThe deposit is non-refundable.",
            "The deposit is refundable.", mode="hybrid", scorer=scorer,
        )[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertIn("Conflicting same-topic policy rules", result.deterministic_rules)

    def test_hybrid_overrides_entailment_for_numeric_negation_and_explicit_condition_conflicts(self):
        scorer = Mock()
        scorer.score.return_value = [ENTAILS]
        for premise, claim in (
            ("Reports are stored for 30 days.", "Reports are stored for 90 days."),
            ("The setup fee is non-refundable.", "The setup fee is refundable."),
            ("Members may borrow games only with approval.", "Members may borrow games without approval."),
        ):
            with self.subTest(claim=claim):
                result = check(premise, claim, mode="hybrid", scorer=scorer)[0]
                self.assertIs(result.verdict, Verdict.CONTRADICTED)
                self.assertEqual(result.nli_evidence[0].scores.classification, "entailment")
                self.assertIn("Explicit same-scope rule conflict", result.deterministic_rules)

    def test_hybrid_blocks_unsupported_eligibility_unit_and_scope_expansions(self):
        scorer = Mock()
        scorer.score.return_value = [ENTAILS]
        for premise, claim in (
            ("Members may borrow games with approval.", "Members may borrow games."),
            ("Members may borrow games.", "Guests may borrow games."),
            ("Reports are stored for 30 days.", "Reports are stored for 30 weeks."),
            ("Customers can collect their orders.", "Customers can collect their orders and receive a free gift."),
        ):
            with self.subTest(claim=claim):
                result = check(premise, claim, mode="hybrid", scorer=scorer)[0]
                self.assertIs(result.verdict, Verdict.UNSUPPORTED)
                self.assertTrue(result.deterministic_rules)

    def test_hybrid_blocks_numeric_conflict_for_an_unrelated_subject(self):
        scorer = Mock()
        scorer.score.return_value = [CONTRADICTS]
        result = check(
            "Receipts are retained for 30 days.", "Waste samples are retained for 90 days.",
            mode="hybrid", scorer=scorer,
        )[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertTrue(result.deterministic_rules)

    def test_hybrid_allows_paraphrase_without_a_lexical_rule(self):
        scorer = Mock()
        scorer.score.return_value = [ENTAILS]
        result = check("Children travel free.", "Kids ride at no charge.", mode="hybrid", scorer=scorer)[0]
        self.assertIs(result.verdict, Verdict.SUPPORTED)

    def test_overlength_passage_is_reported_without_truncation(self):
        scorer = Mock()
        scorer.score.return_value = [ENTAILS, None]
        result = check("Policy sentence one.\nPolicy sentence two.", "A claim.", mode="semantic", scorer=scorer)[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertIn("token limit", result.reason)
        self.assertEqual(result.evidence, "Policy sentence two.")

    def test_model_errors_are_not_replaced_with_lexical_results(self):
        scorer = Mock()
        scorer.score.side_effect = NLIError("Model missing")
        for mode in ("semantic", "hybrid"):
            with self.subTest(mode=mode), self.assertRaisesRegex(NLIError, "Model missing"):
                check("Members may borrow games.", "Members may borrow games.", mode=mode, scorer=scorer)

    def test_long_reference_keeps_exact_matches_and_limits_overlap_shortlist(self):
        reference = reference_clauses(
            "\n".join(["Members collect a handbook."] * 29 + ["Members may borrow games."])
        )
        candidates = semantic_candidates("Members may borrow games.", reference)
        self.assertEqual(len(candidates), 13)
        self.assertEqual(candidates[0].quote.line, 30)


@unittest.skipUnless(os.environ.get("RUN_NLI_INTEGRATION") == "1", "optional CPU model integration test")
class ModelIntegrationTests(unittest.TestCase):
    def test_real_checkpoint_scores_exact_and_opposite_claims_and_skips_long_pair(self):
        model = RobertaNLI(os.environ.get("GROUND_CHECK_MODEL", BASE_MODEL), offline=True)
        scores = model.score([
            ("The permit is valid.", "The permit is valid."),
            ("The permit is valid.", "The permit is not valid."),
            ("The permit is valid. " * 150, "The permit is valid."),
        ])
        self.assertEqual(scores[0].classification, "entailment")
        self.assertEqual(scores[1].classification, "contradiction")
        self.assertAlmostEqual(scores[0].entailment + scores[0].neutral + scores[0].contradiction, 1.0, places=5)
        self.assertIsNone(scores[2])
