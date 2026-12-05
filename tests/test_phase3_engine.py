"""Unit tests for Phase 3 InterviewEngine: follow-ups, overrides, ai_only 10-turn limit, and notes."""

import json
import os
import tempfile
import unittest

from interviewer.copilot import MyCopilot
from tests.test_phase2_analyzer_planner import _clone_candidate


class TestPhase3Engine(unittest.TestCase):
    def _start_copilot(self, cand_name: str, tmp_dir: str, mode: str = "copilot") -> MyCopilot:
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

    def test_followup_capped_at_one_and_notes_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            cop = self._start_copilot("candidate_02", tmp, mode="copilot")
            # Notes before turn 1 must be valid
            pre_notes = cop.notes()
            self.assertEqual(pre_notes["verified"], [])
            self.assertEqual(pre_notes["contradicted"], [])
            self.assertGreater(len(pre_notes["unclear"]), 0)

            s1 = cop.suggest()
            cop.asked(s1["question"])
            fb1 = cop.record("I don't remember, maybe something with Java.")
            self.assertIsNotNone(fb1["follow_up"])

            # Next suggestion must be the queued follow-up
            s2 = cop.suggest()
            self.assertEqual(s2["question"], fb1["follow_up"])
            cop.asked(s2["question"])
            fb2 = cop.record("Still not sure.")
            # At most 1 follow-up per topic: follow_up must now be None
            self.assertIsNone(fb2["follow_up"])

            # Next suggestion advances to a new seed question
            s3 = cop.suggest()
            self.assertNotEqual(s3["question"], s2["question"])

    def test_override_question_and_contradiction_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cop = self._start_copilot("candidate_06", tmp, mode="copilot")
            cop.suggest()
            # Interviewer asks their own question about emberkv build
            cop.asked("Does emberkv compile cleanly with make right now?")
            fb = cop.record("Yes, emberkv builds cleanly with zero errors and all tests pass.")
            self.assertIn("contradict", fb["assessment"].lower())
            notes = cop.notes()
            self.assertEqual(len(notes["contradicted"]), 1)
            ev_types = {e["type"] for e in notes["contradicted"][0]["evidence"]}
            self.assertIn("answer", ev_types)
            self.assertTrue(ev_types & {"code", "commit", "build"})

    def test_ai_only_runs_full_10_questions_and_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            cop = self._start_copilot("candidate_01", tmp, mode="ai_only")
            for i in range(10):
                s = cop.suggest()
                self.assertIsNotNone(s["question"], f"Stopped early at turn {i + 1}")
                cop.asked(s["question"])
                cop.record(
                    "In Tlawng Raft we used a fixed timestep of 1/60s and seeded PRNG in river.js "
                    "because deterministic replay makes testing easier, and at 10x scale canvas draw calls bottleneck."
                )
            s11 = cop.suggest()
            self.assertIsNone(s11["question"])


if __name__ == "__main__":
    unittest.main()
