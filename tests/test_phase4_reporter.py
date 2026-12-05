"""Unit tests for Phase 4 final report aggregator: asymmetric verdicts, zero turns, skill levels."""

import os
import tempfile
import unittest

from interviewer.copilot import MyCopilot
from tests.test_phase2_analyzer_planner import _clone_candidate


class TestPhase4Reporter(unittest.TestCase):
    def _start(self, cand_name: str, tmp_dir: str, mode: str = "copilot") -> MyCopilot:
        res, jd, repos, builds = _clone_candidate(cand_name, tmp_dir)
        res_path = os.path.join(tmp_dir, "resume.txt")
        jd_path = os.path.join(tmp_dir, "jd.md")
        with open(res_path, "w", encoding="utf-8") as fh:
            fh.write(res)
        with open(jd_path, "w", encoding="utf-8") as fh:
            fh.write(jd)
        cop = MyCopilot(llm=None)
        cop.start(
            resume={"pdf_path": res_path, "text_path": res_path},
            repos=repos,
            job_description={"path": jd_path},
            build_results=builds,
            mode=mode,
        )
        return cop

    def test_zero_turns_returns_inconclusive_and_null_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            cop = self._start("candidate_01", tmp)
            rep = cop.report()
            self.assertEqual(rep["verdict"], "Inconclusive")
            self.assertTrue(all(p["verdict"] == "Inconclusive" for p in rep["projects"]))
            self.assertTrue(all(v["level"] is None for v in rep["skills"].values()))
            self.assertIn("not assessed", rep["summary"].lower())

    def test_strong_genuine_author_gets_author_and_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            cop = self._start("candidate_01", tmp)
            # Answer turns covering selfchat and tlawng-raft across ownership & understanding
            cop.asked("Which part of selfchat did you write and how did you debug selfchat/store.py?")
            cop.record(
                "In selfchat/store.py I wrote the append-only JSONL storage and fixed the cut-off line bug "
                "using Python json and os, because an interrupted write should not corrupt earlier notes."
            )
            cop.asked("In Tlawng Raft, how does src/game.js use a fixed timestep and seeded RNG?")
            cop.record(
                "In src/game.js and src/rng.js we step physics at 1/60s with a seeded PRNG instead of Math.random "
                "because deterministic replay lets headless bot tests and canvas rendering reproduce any river; "
                "at 10x entity scale draw calls and collision checks would bottleneck."
            )
            rep = cop.report()
            self.assertEqual(rep["verdict"], "Author")
            self.assertEqual({p["verdict"] for p in rep["projects"]}, {"Author"})
            self.assertIsNotNone(rep["skills"]["ownership"]["level"])
            self.assertIsNotNone(rep["skills"]["understanding"]["level"])

    def test_asymmetric_git_anomaly_with_strong_vs_weak_answers(self):
        # candidate_05 has low_commit_count on sprint-board
        with tempfile.TemporaryDirectory() as tmp:
            cop_strong = self._start("candidate_05", tmp)
            cop_strong.asked("How does sprint-board store and update board state?")
            cop_strong.record(
                "In sprint-board server.js and public/app.js we manage columns, tasks, status transitions, "
                "and JSON persistence in Node without external frameworks because simple state stays easy to test."
            )
            rep_strong = cop_strong.report()
            sb_strong = [p for p in rep_strong["projects"] if p["repo"] == "sprint-board"][0]
            # Strong live answers prevent false accusation -> Inconclusive (not Not Author)
            self.assertEqual(sb_strong["verdict"], "Inconclusive")

        with tempfile.TemporaryDirectory() as tmp:
            cop_weak = self._start("candidate_05", tmp)
            cop_weak.asked("How does sprint-board store and update board state?")
            cop_weak.record("I forgot how it works, maybe just standard JavaScript.")
            rep_weak = cop_weak.report()
            sb_weak = [p for p in rep_weak["projects"] if p["repo"] == "sprint-board"][0]
            # Git anomaly + weak/unclear live answers -> Not Author
            self.assertEqual(sb_weak["verdict"], "Not Author")

    def test_partial_author_mixed_projects_yields_overall_inconclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            cop = self._start("candidate_02", tmp)
            # Strong answer on Splitkar
            cop.asked("How does Splitkar settle balances in integer paise?")
            cop.record(
                "In Splitkar Ledger and Settlement Java classes we convert rupees to integer paise and greedily match "
                "max debtor with max creditor because avoiding floats prevents rounding drift."
            )
            # Contradictory sole-ownership claim on Campus Eats (multi-author repo)
            cop.asked("Did you write Campus Eats yourself?")
            cop.record("Yes, I wrote everything in Campus Eats completely solo from scratch.")
            rep = cop.report()
            verdicts = {p["repo"]: p["verdict"] for p in rep["projects"]}
            self.assertEqual(verdicts["splitkar"], "Author")
            self.assertEqual(verdicts["campus-eats"], "Not Author")
            self.assertEqual(rep["verdict"], "Inconclusive")


if __name__ == "__main__":
    unittest.main()
