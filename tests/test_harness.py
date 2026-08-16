"""Tests that do not touch the API.

The grader call is stubbed, so these cover the parts that break silently:
failure handling, the pass/fail gate, manifest compatibility, and the prompt
ordering that prompt caching depends on.
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from genai_eval import batch, manifest
from genai_eval.graders import BUILTIN, resolve
from genai_eval.graders.base import _content, run_grader
from genai_eval.spec import BatchSpec


def make_image(path, size=(64, 64)):
    Image.new("RGB", size, (120, 90, 60)).save(path)
    return str(path)


def fake_client(payload=None, *, stop_reason="end_turn", raw=None):
    """A stand-in for anthropic.Anthropic with a canned verdict."""
    text = raw if raw is not None else json.dumps(payload)
    msg = SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5,
                              cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )
    return SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg))


GOOD = {"score": 90, "critical": False, "issues": [], "notes": "clean"}


class TestGraderFailureHandling(unittest.TestCase):
    """A grader must never raise. It fails the image instead."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.spec = BatchSpec(batch="t")
        self.grader = BUILTIN["anatomy"]

    def tearDown(self):
        self.tmp.cleanup()

    def test_corrupt_image_fails_instead_of_raising(self):
        bad = self.dir / "corrupt.png"
        bad.write_text("not a png")
        v = run_grader(self.grader, self.spec, str(bad), client=fake_client(GOOD))
        self.assertTrue(v["critical"])
        self.assertTrue(v["errored"])
        self.assertEqual(v["score"], 0.0)

    def test_missing_image_fails_instead_of_raising(self):
        v = run_grader(self.grader, self.spec, str(self.dir / "nope.png"),
                       client=fake_client(GOOD))
        self.assertTrue(v["critical"])
        self.assertIn("not found", v["issues"][0].lower())

    def test_malformed_verdict_fails(self):
        img = make_image(self.dir / "a.png")
        v = run_grader(self.grader, self.spec, img, client=fake_client(raw="{not json"))
        self.assertTrue(v["critical"])
        self.assertTrue(v["errored"])

    def test_verdict_missing_required_key_fails(self):
        img = make_image(self.dir / "a.png")
        v = run_grader(self.grader, self.spec, img,
                       client=fake_client({"score": 90}))  # no "critical"
        self.assertTrue(v["critical"])

    def test_truncated_at_max_tokens_fails(self):
        img = make_image(self.dir / "a.png")
        v = run_grader(self.grader, self.spec, img,
                       client=fake_client(GOOD, stop_reason="max_tokens"))
        self.assertTrue(v["critical"])
        self.assertIn("truncated", v["issues"][0].lower())

    def test_refusal_fails(self):
        img = make_image(self.dir / "a.png")
        v = run_grader(self.grader, self.spec, img,
                       client=fake_client(GOOD, stop_reason="refusal"))
        self.assertTrue(v["critical"])

    def test_score_is_clamped_to_0_1(self):
        img = make_image(self.dir / "a.png")
        v = run_grader(self.grader, self.spec, img,
                       client=fake_client({**GOOD, "score": 250}))
        self.assertEqual(v["score"], 1.0)


class TestPromptOrdering(unittest.TestCase):
    """Caching is a prefix match. Stable content must precede the volatile image."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.ref = make_image(self.dir / "ref.png")
        self.img = make_image(self.dir / "shot.png")
        self.spec = BatchSpec(batch="t", rules="r", references=[self.ref])

    def tearDown(self):
        self.tmp.cleanup()

    def test_reference_images_come_before_the_generated_image(self):
        blocks = _content(BUILTIN["character"], self.spec, self.img)
        image_idx = [i for i, b in enumerate(blocks) if b["type"] == "image"]
        self.assertGreater(len(image_idx), 1, "expected reference + generated image")
        # The generated image is always last.
        self.assertEqual(image_idx[-1], len(blocks) - 1)

    def test_exactly_one_cache_breakpoint_and_it_precedes_the_generated_image(self):
        blocks = _content(BUILTIN["character"], self.spec, self.img)
        marks = [i for i, b in enumerate(blocks) if "cache_control" in b]
        self.assertEqual(len(marks), 1, "exactly one breakpoint")
        self.assertLess(marks[0], len(blocks) - 1,
                        "breakpoint must not sit on the volatile generated image")

    def test_prefix_is_identical_across_images_in_a_batch(self):
        """If it isn't, nothing ever reads the cache."""
        other = make_image(self.dir / "shot2.png", size=(80, 80))
        cut = lambda blocks: blocks[:max(  # noqa: E731
            i for i, b in enumerate(blocks) if "cache_control" in b) + 1]
        a = cut(_content(BUILTIN["character"], self.spec, self.img))
        b = cut(_content(BUILTIN["character"], self.spec, other))
        self.assertEqual(a, b)


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.spec = BatchSpec(batch="b1", spec="s", pass_threshold=0.7)

    def _verdict(self, name, score, critical=False, issues=()):
        return {"grader": name, "score": score, "critical": critical, "issues": list(issues),
                "notes": "", "errored": False, "cache_read_tokens": 0,
                "cache_write_tokens": 0, "input_tokens": 10, "output_tokens": 5}

    def test_keeps_the_hand_written_manifest_shape(self):
        m = manifest.build(self.spec, {"/x/a.png": [self._verdict("anatomy", 0.9)]}, "m")
        for key in ("batch", "spec", "total", "passed", "failed", "images"):
            self.assertIn(key, m)
        img = m["images"][0]
        self.assertEqual(img["file"], "a.png")
        self.assertIn(img["status"], ("PASS", "FAIL"))

    def test_high_score_passes(self):
        m = manifest.build(self.spec, {"/x/a.png": [self._verdict("anatomy", 0.9)]}, "m")
        self.assertEqual(m["images"][0]["status"], "PASS")
        self.assertEqual(m["failed"], 0)

    def test_critical_fails_even_at_a_perfect_score(self):
        v = self._verdict("character", 1.0, critical=True, issues=["wrong character"])
        m = manifest.build(self.spec, {"/x/a.png": [v]}, "m")
        self.assertEqual(m["images"][0]["status"], "FAIL")
        self.assertEqual(m["images"][0]["critical"], ["character"])

    def test_below_threshold_fails(self):
        m = manifest.build(self.spec, {"/x/a.png": [self._verdict("anatomy", 0.5)]}, "m")
        self.assertEqual(m["images"][0]["status"], "FAIL")

    def test_issues_are_prefixed_with_their_grader(self):
        v = self._verdict("anatomy", 0.2, issues=["six fingers"])
        m = manifest.build(self.spec, {"/x/a.png": [v]}, "m")
        self.assertEqual(m["images"][0]["issues"], ["[anatomy] six fingers"])

    def test_overall_score_averages_the_graders(self):
        vs = [self._verdict("anatomy", 1.0), self._verdict("text", 0.0)]
        m = manifest.build(self.spec, {"/x/a.png": vs}, "m")
        self.assertAlmostEqual(m["images"][0]["overall_score"], 0.5)


class TestSpecAndGraders(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_unknown_grader_name_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve(["nonexistent"])

    def test_empty_grader_list_means_all(self):
        self.assertEqual(len(resolve([])), len(BUILTIN))

    def test_unknown_spec_field_is_rejected(self):
        p = self.dir / "s.json"
        p.write_text(json.dumps({"batch": "b", "typo_field": 1}))
        with self.assertRaises(ValueError):
            BatchSpec.load(str(p))

    def test_small_reference_is_warned_about(self):
        small = make_image(self.dir / "small.png", size=(200, 300))
        warnings = BatchSpec(batch="b", references=[small]).reference_warnings()
        self.assertTrue(any("too small" in w for w in warnings))

    def test_large_reference_is_not_warned_about(self):
        big = make_image(self.dir / "big.png", size=(1200, 1200))
        self.assertEqual(BatchSpec(batch="b", references=[big]).reference_warnings(), [])

    def test_missing_reference_is_warned_about_and_dropped(self):
        s = BatchSpec(batch="b", references=[str(self.dir / "gone.png")])
        self.assertTrue(any("not found" in w for w in s.reference_warnings()))
        self.assertEqual(s.existing_references(), [])


class TestBatchRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_find_images_ignores_non_images_and_subdirs(self):
        make_image(self.dir / "a.png")
        (self.dir / "notes.txt").write_text("x")
        (self.dir / "sub").mkdir()
        make_image(self.dir / "sub" / "b.png")
        self.assertEqual([Path(p).name for p in batch.find_images(str(self.dir))], ["a.png"])

    def test_warmup_skips_undecodable_images(self):
        """If the warm-up image can't decode, no cache entry is written and the
        whole fan-out runs cold. Warm on the first image that actually opens."""
        (self.dir / "a_corrupt.png").write_text("not a png")
        good = make_image(self.dir / "b_good.png")
        self.assertEqual(batch._first_decodable(batch.find_images(str(self.dir))), good)

    def test_first_decodable_returns_none_when_nothing_decodes(self):
        (self.dir / "x.png").write_text("nope")
        self.assertIsNone(batch._first_decodable(batch.find_images(str(self.dir))))

    def test_all_images_graded_exactly_once(self):
        for n in ("a", "b", "c"):
            make_image(self.dir / f"{n}.png")
        spec = BatchSpec(batch="b", graders=["anatomy", "text"])
        results = batch.run_batch(spec, batch.find_images(str(self.dir)),
                                  client=fake_client(GOOD))
        self.assertEqual(len(results), 3)
        for path, verdicts in results.items():
            self.assertEqual(len(verdicts), 2, f"{path} graded {len(verdicts)} times")

    def test_one_unreadable_image_does_not_kill_the_batch(self):
        make_image(self.dir / "good.png")
        (self.dir / "bad.png").write_text("not a png")
        spec = BatchSpec(batch="b", graders=["anatomy"])
        results = batch.run_batch(spec, batch.find_images(str(self.dir)),
                                  client=fake_client(GOOD))
        self.assertEqual(len(results), 2)
        m = manifest.build(spec, results, "m")
        self.assertEqual(m["total"], 2)
        self.assertEqual(m["failed"], 1, "only the unreadable image should fail")


if __name__ == "__main__":
    unittest.main()
