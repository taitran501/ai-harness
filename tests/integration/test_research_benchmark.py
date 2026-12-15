"""The benchmark should fail on both wasted trials and over-restrictive gating."""
import unittest
from unittest.mock import patch

from tools.benchmark_research_agent import run_benchmark


class ResearchBenchmarkTests(unittest.TestCase):
    def test_two_cycles_reopen_history_and_change_the_untested_direction(self):
        result = run_benchmark(2)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["summary"]["correct_admissions"], 12)
        self.assertEqual(result["summary"]["distinct_scripted_mechanisms"], 3)
        self.assertEqual(set(result["summary"]["restart_checks"].values()), {2})

    def test_injected_wrong_decisions_fail_the_gate_in_both_directions(self):
        with patch("tools.benchmark_research_agent._admission", side_effect=[
            "admitted", "needs_reason", "needs_reason", "confounded", "admitted", "needs_reason",
        ]):
            result = run_benchmark(1)
        self.assertFalse(result["passed"])
        self.assertEqual(result["summary"]["unintended_admissions"], 1)
        self.assertEqual(result["summary"]["false_blocks"], 1)
