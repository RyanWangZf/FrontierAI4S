"""Archive completeness and explicit failure accounting for organizer runs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import grade
from replay_reference import replay


class ReplayTest(unittest.TestCase):
    def test_partial_archive_cannot_implicitly_redefine_an_anchor(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            requests = {rid: {"run": {"seeds": [101], "num_samples": 1}} for rid in "ab"}
            predictions = root / "archive"
            predictions.mkdir()
            (predictions / "a.cif").write_text("invalid")
            with patch.object(grade, "suite_requests", return_value=requests), \
                    patch.object(grade, "suite_targets", return_value=dict.fromkeys(grade.TRACKS)), \
                    patch.object(grade, "_score_accepted_predictions") as score:
                for missing in (set(), {"a", "b"}, {"c"}):
                    with self.assertRaisesRegex(ValueError, "explicitly account"):
                        replay(root, predictions, root / "out", None, missing)
                score.assert_not_called()
                replay(root, predictions, root / "out", None, {"b"})
                self.assertEqual(score.call_args.args[4], [])
                self.assertEqual(len(score.call_args.args[5]), 1)
                self.assertFalse(score.call_args.kwargs["label_isolated_sandbox"])
