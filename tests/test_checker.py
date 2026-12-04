import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from policy_checker import Verdict, check
from policy_checker.parsing import extract_claims, parse_rule
from policy_checker.retrieval import reference_clauses, retrieve_evidence


ROOT = Path(__file__).resolve().parents[1]


class ExampleCasesTests(unittest.TestCase):
    def test_examples_match_independently_written_expected_outcomes(self):
        policy = (ROOT / "examples" / "reference_policy.txt").read_text(encoding="utf-8")
        answer = (ROOT / "examples" / "generated_answer.txt").read_text(encoding="utf-8")
        expected = json.loads(
            (ROOT / "examples" / "expected_outcomes.json").read_text(encoding="utf-8")
        )

        results = check(policy, answer)
        actual = [{"claim": r.claim, "verdict": r.verdict.value} for r in results]
        self.assertEqual(actual, expected)

        for case in results:
            if case.verdict is not Verdict.UNSUPPORTED:
                self.assertTrue(case.evidence, case.claim)
                self.assertIn(case.evidence, policy)
                self.assertTrue(case.reason)

    def test_three_original_cases_match_verdicts_and_exact_evidence(self):
        for name in ("guest-badges", "diagnostic-bundles", "audit-exports"):
            with self.subTest(case=name):
                directory = ROOT / "examples" / name
                policy = (directory / "reference.txt").read_text(encoding="utf-8")
                answer = (directory / "answer.txt").read_text(encoding="utf-8")
                expected = json.loads((directory / "expected.json").read_text(encoding="utf-8"))
                actual = []
                for result in check(policy, answer):
                    self.assertTrue(result.reason)
                    actual.append({
                        "claim": result.claim,
                        "verdict": result.verdict.value,
                        "evidence": result.evidence,
                        "line": result.evidence_quotes[0].line if result.evidence_quotes else None,
                    })
                self.assertEqual(actual, expected)


class ExtractionTests(unittest.TestCase):
    def test_splits_sentences_and_obvious_independent_clauses(self):
        claims = extract_claims(
            "Audit logs stay for 30 days. Access reviews happen quarterly, and "
            "Password resets require identity verification."
        )
        self.assertEqual(
            claims,
            [
                "Audit logs stay for 30 days.",
                "Access reviews happen quarterly.",
                "Password resets require identity verification.",
            ],
        )

    def test_empty_answer_has_no_claims(self):
        self.assertEqual(extract_claims(" \n "), [])

    def test_does_not_split_a_compound_with_unclear_condition_scope(self):
        claim = "Editors may publish drafts and reviewers may release files with approval."
        self.assertEqual(extract_claims(claim), [claim])

    def test_splits_bullets_and_lowercase_independent_clauses(self):
        self.assertEqual(
            extract_claims("- Fees are refundable and deposits are non-refundable.\n* A note."),
            ["Fees are refundable.", "deposits are non-refundable.", "A note."],
        )

    def test_preserves_a_fragment_when_a_compound_cannot_be_split(self):
        claim = "Editors may publish drafts and release files."
        self.assertEqual(extract_claims(claim), [claim])


class VerificationTests(unittest.TestCase):
    def test_numeric_mismatch_is_contradicted(self):
        result = check("Audit logs are retained for 30 days.", "Audit logs are retained for 90 days.")[0]
        self.assertIs(result.verdict, Verdict.CONTRADICTED)
        self.assertIn("number", result.reason.lower())

    def test_refundable_polarity_mismatch_is_contradicted(self):
        result = check("Subscription fees are non-refundable.", "Subscription fees are refundable.")[0]
        self.assertIs(result.verdict, Verdict.CONTRADICTED)

    def test_omitted_policy_condition_is_unsupported(self):
        policy = "Employees may access customer records only when assigned to the case."
        result = check(policy, "Employees may access customer records.")[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertIn("condition", result.reason.lower())

    def test_omitted_when_condition_is_unsupported(self):
        policy = "Employees may access records when assigned to the case."
        result = check(policy, "Employees may access records.")[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)

    def test_explicit_absence_of_required_approval_is_contradicted(self):
        result = check(
            "Editors may publish drafts only with manager approval.",
            "Editors may publish drafts without manager approval.",
        )[0]
        self.assertIs(result.verdict, Verdict.CONTRADICTED)
        self.assertIn("approval", result.reason)

    def test_necessary_condition_does_not_establish_sufficient_permission(self):
        result = check(
            "Editors may publish drafts only when assigned to the project.",
            "Editors may publish drafts when assigned to the project.",
        )[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)

    def test_shared_words_cannot_change_actor_or_reverse_roles(self):
        scenarios = (
            ("Managers may approve requests.", "Assistants may approve requests."),
            ("Reviewers may notify managers.", "Managers may notify reviewers."),
        )
        for policy, claim in scenarios:
            with self.subTest(claim=claim):
                self.assertIs(check(policy, claim)[0].verdict, Verdict.UNSUPPORTED)

    def test_numeric_units_and_cap_semantics_must_match(self):
        policy = "Receipts are retained for up to 30 days."
        answer = "Receipts are retained for 30 weeks. Receipts are retained for 20 days."
        self.assertEqual([result.verdict for result in check(policy, answer)], [Verdict.UNSUPPORTED] * 2)

    def test_policy_cap_does_not_itself_establish_permission(self):
        policy = "Receipts are retained for at most 30 days."
        answer = "Receipts may be retained for up to 30 days."
        self.assertIs(check(policy, answer)[0].verdict, Verdict.UNSUPPORTED)

    def test_known_polarity_paraphrase_is_supported(self):
        result = check("The deposit is non-refundable.", "The deposit is not refundable.")[0]
        self.assertIs(result.verdict, Verdict.SUPPORTED)

    def test_unparsed_exception_blocks_an_otherwise_matching_claim(self):
        policy = "Editors may publish drafts. Editors may publish drafts except on weekends."
        result = check(policy, "Editors may publish drafts.")[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertEqual(len(result.evidence_quotes), 2)

    def test_questions_and_quoted_rule_text_do_not_establish_support(self):
        for policy in ("Editors may publish drafts?", '"Editors may publish drafts."'):
            with self.subTest(policy=policy):
                self.assertIs(check(policy, "Editors may publish drafts.")[0].verdict, Verdict.UNSUPPORTED)

    def test_reference_quotes_keep_exact_punctuation_and_line_numbers(self):
        result = check(
            "The deposit is non-refundable.\n\n- The fee is non-refundable!",
            "The fee is not refundable.",
        )[0]
        self.assertIs(result.verdict, Verdict.SUPPORTED)
        self.assertEqual(result.evidence, "- The fee is non-refundable!")
        self.assertEqual(result.evidence_quotes[0].line, 3)

    def test_permission_cannot_be_upgraded_to_requirement(self):
        result = check("Employees may access records.", "Employees must access records.")[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)

    def test_unsupported_addition_is_not_accepted(self):
        policy = "Support staff may reset passwords after identity verification."
        result = check(policy, "Support staff may reset passwords after identity verification by video call.")[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)

    def test_unmatched_claim_returns_unsupported_without_evidence(self):
        result = check("Audit logs are retained for 30 days.", "Offices close at 5 pm.")[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertIsNone(result.evidence)

    def test_empty_inputs_are_safe(self):
        no_reference = check("", "A claim.")[0]
        self.assertIs(no_reference.verdict, Verdict.UNSUPPORTED)
        self.assertIsNone(no_reference.evidence)
        self.assertEqual(check("A policy.", "  \n"), [])
        self.assertEqual(check("  \n", "A claim.")[0].verdict, Verdict.UNSUPPORTED)
        with self.assertRaises(TypeError):
            check(None, "A claim.")

    def test_zero_overlap_retrieval_is_empty(self):
        claim = parse_rule("Visitors may park onsite.")
        reference = reference_clauses("Audit logs are retained for 30 days.")
        self.assertIsNotNone(claim)
        self.assertEqual(retrieve_evidence(claim, reference), [])

    def test_multiple_claims_are_checked_independently(self):
        results = check(
            "Audit logs are retained for 30 days.",
            "Audit logs are retained for 30 days. Audit logs are retained for 90 days.",
        )
        self.assertEqual([r.verdict for r in results], [Verdict.SUPPORTED, Verdict.CONTRADICTED])

    def test_ambiguous_conflicting_evidence_is_not_silently_accepted(self):
        results = check(
            "Audit logs are retained for 30 days. Audit logs are retained for 90 days.",
            "Audit logs are retained for 30 days.",
        )
        self.assertIs(results[0].verdict, Verdict.UNSUPPORTED)
        self.assertIn("conflict", results[0].reason.lower())
        self.assertEqual(len(results[0].evidence_quotes), 2)

    def test_conflicting_reference_is_ambiguous_even_for_a_third_value(self):
        result = check(
            "Receipts are retained for 30 days. Receipts are retained for 90 days.",
            "Receipts are retained for 60 days.",
        )[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertEqual(len(result.evidence_quotes), 2)

    def test_overlapping_permission_and_prohibition_have_no_assumed_precedence(self):
        result = check(
            "Librarians must not lend archival books.\nLibrarians may lend archival books with curator approval.",
            "Librarians may lend archival books with curator approval.",
        )[0]
        self.assertIs(result.verdict, Verdict.UNSUPPORTED)
        self.assertEqual(len(result.evidence_quotes), 2)

    def test_cli_runs_example_files(self):
        completed = subprocess.run(
            [
                sys.executable, "-B",
                "-m",
                "policy_checker",
                "--reference",
                str(ROOT / "examples" / "reference_policy.txt"),
                "--answer",
                str(ROOT / "examples" / "generated_answer.txt"),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("[SUPPORTED]", completed.stdout)
        self.assertIn("[CONTRADICTED]", completed.stdout)
        self.assertIn("[UNSUPPORTED]", completed.stdout)

    def test_cli_demo_runs_all_three_cases(self):
        completed = subprocess.run(
            [sys.executable, "-B", "-m", "policy_checker", "--demo"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for name in ("guest-badges", "diagnostic-bundles", "audit-exports"):
            self.assertIn(name, completed.stdout)
        self.assertEqual(completed.stdout.count("[SUPPORTED]"), 3)
        self.assertEqual(completed.stdout.count("[CONTRADICTED]"), 3)
        self.assertEqual(completed.stdout.count("[UNSUPPORTED]"), 3)

    def test_cli_rejects_empty_input_files(self):
        with tempfile.NamedTemporaryFile(dir=ROOT, delete_on_close=False) as temporary:
            temporary.write(b" \n")
            temporary.close()
            empty = Path(temporary.name)
            policy = ROOT / "examples" / "guest-badges" / "reference.txt"
            answer = ROOT / "examples" / "guest-badges" / "answer.txt"
            for paths, invalid_label in (((empty, answer), "reference"), ((policy, empty), "answer")):
                with self.subTest(input=invalid_label):
                    completed = subprocess.run(
                        [sys.executable, "-B", "-m", "policy_checker", "--reference", str(paths[0]),
                         "--answer", str(paths[1])],
                        cwd=ROOT, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(completed.returncode, 2)
                    self.assertIn(f"{invalid_label} file is empty", completed.stderr)


if __name__ == "__main__":
    unittest.main()
