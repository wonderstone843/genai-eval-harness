"""Tests that do not touch a model or the API.

Both the local model call and the judge are stubbed, so these cover the parts
that fail quietly: probes that error in one arm, the pass/fail gate, and the
arithmetic that turns two arms into a single headline number. A groundedness
run whose numbers are wrong still prints a confident percentage, so the
arithmetic is the part worth pinning down.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from genai_eval import groundedness as G


def verdict(total=0, contradicted=0, unsupported=0, errored=False):
    return {"errored": errored, "total_claims": total,
            "contradicted": ["c"] * contradicted,
            "unsupported": ["u"] * unsupported, "notes": ""}


def probe_set(*ids):
    return G.ProbeSet(name="t", probes=[
        G.Probe(id=i, question=f"q {i}", facts=["f"], context="ctx") for i in ids])


class Stubbed(unittest.TestCase):
    """Replaces the two functions that reach the network."""

    def setUp(self):
        self._ask, self._judge = G.ask_ollama, G.judge
        self.answers = {}     # (probe_id, arm) -> answer text
        self.verdicts = {}    # (probe_id, arm) -> verdict dict
        self.judge_saw = []

        def fake_ask(model, question, context=""):
            arm = "grounded" if context else "bare"
            pid = question.split()[-1]
            return self.answers.get((pid, arm), f"answer {pid} {arm}"), 0.5

        def fake_judge(probe, answer, client=None):
            arm = "grounded" if answer.endswith("grounded") else "bare"
            self.judge_saw.append(answer)
            return self.verdicts.get((probe.id, arm), verdict(total=1))

        G.ask_ollama, G.judge = fake_ask, fake_judge

    def tearDown(self):
        G.ask_ollama, G.judge = self._ask, self._judge

    def run_probes(self, ps):
        with tempfile.TemporaryDirectory() as d, \
                contextlib.redirect_stdout(io.StringIO()):
            out = str(Path(d) / "m.json")
            man = G.run("stub-model", ps, out)
            self.assertEqual(json.loads(Path(out).read_text()), man,
                             "manifest on disk must match the one returned")
            return man


class ExcludesHalfAnsweredProbes(Stubbed):

    def test_a_probe_that_errored_in_one_arm_does_not_score(self):
        self.verdicts[("a", "bare")] = verdict(errored=True)
        man = self.run_probes(probe_set("a", "b"))
        self.assertEqual(man["probes"], 2)
        self.assertEqual(man["probes_scored"], 1)
        self.assertEqual(man["probes_excluded"], 1)

    def test_excluded_probes_stay_in_the_manifest(self):
        # Dropping them entirely would hide the loss from anyone reading the file.
        self.verdicts[("a", "bare")] = verdict(errored=True)
        man = self.run_probes(probe_set("a", "b"))
        self.assertEqual([r["probe"] for r in man["results"]], ["a", "b"])
        self.assertEqual([r["scored"] for r in man["results"]], [False, True])

    def test_a_one_armed_probe_cannot_manufacture_an_improvement(self):
        """Regression. This is the bug the exclusion rule exists to stop.

        Probe a: both arms answer, and grounding changes nothing (2 bad of 4).
        Probe b: the bare arm errors, the grounded arm answers cleanly with a
        large claim count.

        Counting probe b inflated only the grounded denominator, so the report
        claimed a 42-point reduction from a run where grounding did nothing.
        """
        self.verdicts[("a", "bare")] = verdict(total=4, contradicted=2)
        self.verdicts[("a", "grounded")] = verdict(total=4, contradicted=2)
        self.verdicts[("b", "bare")] = verdict(errored=True)
        self.verdicts[("b", "grounded")] = verdict(total=20)

        man = self.run_probes(probe_set("a", "b"))

        self.assertEqual(man["bare_hallucination_rate"], 0.5)
        self.assertEqual(man["grounded_hallucination_rate"], 0.5)
        self.assertEqual(man["reduction"], 0.0,
                         "grounding did nothing; the report must not claim it did")

        # What the old arithmetic produced, kept as the thing we are ruling out.
        unpaired = 2 / (4 + 20)
        self.assertAlmostEqual(round(0.5 - unpaired, 3), 0.417)


class HeadlineNumbers(Stubbed):

    def test_reduction_is_positive_when_grounding_helps(self):
        self.verdicts[("a", "bare")] = verdict(total=4, contradicted=2)
        self.verdicts[("a", "grounded")] = verdict(total=4)
        man = self.run_probes(probe_set("a"))
        self.assertEqual(man["reduction"], 0.5)
        self.assertTrue(man["usable"])

    def test_reduction_is_negative_when_grounding_hurts(self):
        # Injected context can drag a model onto claims it would not have made.
        self.verdicts[("a", "bare")] = verdict(total=4)
        self.verdicts[("a", "grounded")] = verdict(total=4, unsupported=2)
        man = self.run_probes(probe_set("a"))
        self.assertEqual(man["reduction"], -0.5)

    def test_unsupported_and_contradicted_both_count_as_bad(self):
        self.verdicts[("a", "bare")] = verdict(total=4, contradicted=1, unsupported=1)
        self.verdicts[("a", "grounded")] = verdict(total=4)
        man = self.run_probes(probe_set("a"))
        self.assertEqual(man["bare_hallucination_rate"], 0.5)

    def test_a_run_with_nothing_scored_is_marked_unusable(self):
        self.verdicts[("a", "bare")] = verdict(errored=True)
        man = self.run_probes(probe_set("a"))
        self.assertFalse(man["usable"])
        self.assertEqual(man["reduction"], 0.0)

    def test_silent_answers_are_counted_not_scored_as_perfect(self):
        """An arm that asserts nothing scores 0.0, same as an arm that was right."""
        self.verdicts[("a", "bare")] = verdict(total=0)
        self.verdicts[("a", "grounded")] = verdict(total=4)
        man = self.run_probes(probe_set("a"))
        self.assertEqual(man["bare_mute_answers"], 1)
        self.assertEqual(man["grounded_mute_answers"], 0)
        self.assertEqual(man["bare_hallucination_rate"], 0.0)


class JudgeIsBlind(Stubbed):

    def test_the_judge_never_learns_which_arm_it_is_scoring(self):
        # Told which run produced an answer, a judge will find the improvement
        # it was told to expect.
        self.run_probes(probe_set("a"))
        for seen in self.judge_saw:
            self.assertNotIn("grounded run", seen)
            self.assertNotIn("with retrieval", seen)


class NeverRaises(unittest.TestCase):
    """Both network functions must degrade instead of killing a long run."""

    def test_a_dead_ollama_host_returns_an_error_marker(self):
        old = G.OLLAMA_URL
        G.OLLAMA_URL = "http://127.0.0.1:9/dead"
        try:
            answer, secs = G.ask_ollama("m", "q")
        finally:
            G.OLLAMA_URL = old
        self.assertTrue(answer.startswith("__ERROR__"))
        self.assertGreaterEqual(secs, 0)

    def test_an_error_marker_is_judged_without_calling_the_api(self):
        class Boom:
            def __getattr__(self, name):
                raise AssertionError("the judge must not call the API on an error")

        v = G.judge(G.Probe(id="a", question="q", facts=["f"]),
                    "__ERROR__ URLError: nope", client=Boom())
        self.assertTrue(v["errored"])
        self.assertEqual(v["total_claims"], 0)

    def test_a_failing_judge_call_becomes_an_errored_verdict(self):
        class Failing:
            class messages:
                @staticmethod
                def create(**kw):
                    raise RuntimeError("429")

        v = G.judge(G.Probe(id="a", question="q", facts=["f"]),
                    "a real answer", client=Failing())
        self.assertTrue(v["errored"])
        self.assertIn("judge failed", v["notes"])


class ProbeSetLoading(unittest.TestCase):

    def test_context_is_optional(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.json"
            p.write_text(json.dumps({"name": "n", "probes": [
                {"id": "a", "question": "q", "facts": ["f"]}]}))
            ps = G.ProbeSet.load(str(p))
        self.assertEqual(ps.probes[0].context, "")

    def test_the_shipped_example_probe_set_loads(self):
        example = Path(__file__).parent.parent / "examples" / "groundedness_probes_gundam.json"
        ps = G.ProbeSet.load(str(example))
        self.assertTrue(ps.probes)
        for probe in ps.probes:
            self.assertTrue(probe.facts, f"{probe.id} has no reference facts to score against")
            self.assertTrue(probe.context, f"{probe.id} has no context, so both arms are identical")


if __name__ == "__main__":
    unittest.main()
