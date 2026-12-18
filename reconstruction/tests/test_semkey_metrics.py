"""Tests for the CJK surface metrics ``semkey_content_recall``, ``semkey_dist_1``,
``semkey_dist_2`` and ``semkey_head_entropy``.

They use the standard library and run under ``unittest``:

    python -m unittest discover -s tests -v
"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg2x.metrics.semkey_metrics import (
    SemKeyContentRecall,
    SemKeyDistN,
    SemKeyHeadEntropy,
    default_metrics,
)


class SemKeySurfaceMetricsTest(unittest.TestCase):
    def test_chinese_content_recall_is_one_for_identical_text(self):
        m = SemKeyContentRecall()
        refs = ["\u52a0\u62ff\u5927\u771f\u662f\u4e2a\u597d\u5730\u65b9", "\u4e2d\u56fd\u59cb\u7ec8\u575a\u6301\u7ef4\u62a4\u4e16\u754c\u548c\u5e73\u7684\u5916\u4ea4\u653f\u7b56\u5b97\u65e8"]
        self.assertAlmostEqual(m.batch_compute(refs, refs), 1.0)

    def test_chinese_content_recall_drops_single_char_stopwords(self):
        m = SemKeyContentRecall()


        self.assertAlmostEqual(m.batch_compute(["\u56fd\u5bb6"], ["\u6211\u4eec\u7684\u56fd\u5bb6"]), 1.0)
        self.assertAlmostEqual(m.batch_compute(["\u7684"], ["\u6211\u4eec\u7684\u56fd\u5bb6"]), 0.0)

    def test_chinese_dist_uses_characters_not_whole_sentences(self):
        m = SemKeyDistN(n=1)
        preds = ["\u52a0\u62ff\u5927\u771f\u662f\u4e2a\u597d\u5730\u65b9", "\u52a0\u62ff\u5927", "\u4e2d\u56fd"]


        self.assertAlmostEqual(m.batch_compute(preds, [""] * 3), 11 / 14)

    def test_chinese_head_entropy_uses_first_two_characters(self):
        m = SemKeyHeadEntropy()
        self.assertAlmostEqual(
            m.batch_compute(["\u4e2d\u56fd\u7532", "\u4e2d\u56fd\u4e59"], [""] * 2), 0.0)
        self.assertAlmostEqual(
            m.batch_compute(["\u4e2d\u56fd\u7532", "\u7f8e\u56fd\u4e59"], [""] * 2), 1.0)

    def test_english_surface_metrics_are_unchanged(self):
        """Check the English surface-metric values against fixed expectations."""
        preds = [
            "The son was educated at Skipton primary school.",
            "A brown fox ran away",
            "",
            "the of and",
        ]
        refs = [
            "He was educated at Skipton primary school.",
            "The quick brown fox jumps over the lazy dog",
            "Anything here",
            "Dogs chase cats",
        ]
        self.assertAlmostEqual(
            SemKeyContentRecall().batch_compute(preds, refs), 1 / 3)
        self.assertAlmostEqual(
            SemKeyDistN(1).batch_compute(preds, refs), 16 / 17)
        self.assertAlmostEqual(
            SemKeyDistN(2).batch_compute(preds, refs), 1.0)
        self.assertAlmostEqual(
            SemKeyHeadEntropy().batch_compute(preds, refs), math.log2(3))


class SemKeyContractTest(unittest.TestCase):
    def test_four_metric_names_are_registered(self):
        names = set(default_metrics())
        self.assertEqual(len(names), 15)
        for name in (
            "semkey_content_recall", "semkey_dist_1", "semkey_dist_2",
            "semkey_head_entropy",
        ):
            self.assertIn(name, names)

    def test_corpus_metrics_still_reject_single_sample_compute(self):
        for metric in (SemKeyDistN(1), SemKeyDistN(2), SemKeyHeadEntropy()):
            with self.assertRaises(NotImplementedError):
                metric.compute("a", "a")


if __name__ == "__main__":
    unittest.main()
