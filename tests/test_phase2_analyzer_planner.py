"""Unit tests for Phase 2 analyzer, git forensics, team attribution, and planner."""

import json
import os
import subprocess
import tempfile
import unittest

from interviewer.analyzer import analyze_candidate, read_text
from interviewer.evidence import EvidenceValidator
from interviewer.llm import LLMConfig, LocalLLM
from interviewer.planner import build_interview_plan

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _clone_candidate(cand_name: str, tmp_dir: str):
    cand_dir = os.path.join(REPO_ROOT, "src", "candidates", cand_name)
    with open(os.path.join(cand_dir, "candidate.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    resume_text = read_text(os.path.join(cand_dir, meta["resume"]["text"]))
    jd_text = read_text(os.path.join(cand_dir, meta["job_description"]))
    repos = []
    for r in meta["repos"]:
        dest = os.path.join(tmp_dir, r["name"])
        subprocess.run(["git", "clone", "-q", os.path.join(cand_dir, r["bundle"]), dest], check=True)
        repos.append({"name": r["name"], "url": r["url"], "path": dest})
    build_results = []
    for b in meta["build_results"]:
        entry = dict(b)
        entry["build_log_path"] = os.path.join(cand_dir, b["build_log"])
        entry["run_output_path"] = os.path.join(cand_dir, b["run_output"]) if b.get("run_output") else None
        build_results.append(entry)
    return resume_text, jd_text, repos, build_results


class TestPhase2AnalyzerPlanner(unittest.TestCase):
    def test_team_repo_attribution_and_scrubbing_candidate02(self):
        with tempfile.TemporaryDirectory() as tmp:
            resume_text, jd_text, repos, builds = _clone_candidate("candidate_02", tmp)
            validator = EvidenceValidator(
                repos={r["name"]: r["path"] for r in repos},
                resume_text=resume_text,
                job_description_text=jd_text,
                build_results={b["repo"]: b for b in builds},
            )
            analysis = analyze_candidate(resume_text, repos, jd_text, builds, validator)
            ce = analysis.repo_analyses["campus-eats"]
            self.assertEqual(ce.author_summary["[CANDIDATE]"]["commits"], 8)
            self.assertEqual(sum(st["commits"] for st in ce.author_summary.values()), 34)
            self.assertNotIn("Rimjhim", ce.context_bundle)
            self.assertNotIn("Sharvari", ce.context_bundle)
            self.assertIn("[TEAMMATE_", ce.context_bundle)

            bundle = build_interview_plan(analysis, validator, llm=None)
            self.assertEqual(len(bundle.brief["projects"]), 2)
            self.assertEqual(len(bundle.seed_questions), 10)
            areas = {q.area for q in bundle.seed_questions}
            self.assertEqual(areas, {"ownership", "understanding", "design_reasoning", "job_fit"})
            # Equal 5/5 split across 2 projects
            proj_counts = {}
            for q in bundle.seed_questions:
                proj_counts[q.project] = proj_counts.get(q.project, 0) + 1
            self.assertEqual(list(proj_counts.values()), [5, 5])

    def test_forensic_flags_candidate05_and_candidate06(self):
        with tempfile.TemporaryDirectory() as tmp:
            res5, jd5, repos5, builds5 = _clone_candidate("candidate_05", tmp)
            val5 = EvidenceValidator({r["name"]: r["path"] for r in repos5}, res5, jd5, {b["repo"]: b for b in builds5})
            ana5 = analyze_candidate(res5, repos5, jd5, builds5, val5)
            sb = ana5.repo_analyses["sprint-board"]
            self.assertIn("low_commit_count", sb.ownership_flags)

        with tempfile.TemporaryDirectory() as tmp:
            res6, jd6, repos6, builds6 = _clone_candidate("candidate_06", tmp)
            val6 = EvidenceValidator({r["name"]: r["path"] for r in repos6}, res6, jd6, {b["repo"]: b for b in builds6})
            ana6 = analyze_candidate(res6, repos6, jd6, builds6, val6)
            ek = ana6.repo_analyses["emberkv"]
            self.assertIn("build_or_run_failure", ek.ownership_flags)
            self.assertEqual(ek.build_info["status"], "failure")

    def test_consolidated_llm_planner_and_unmatched_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            res2, jd2, repos2, builds2 = _clone_candidate("candidate_02", tmp)
            extra_resume = res2.replace(
                "ACHIEVEMENTS",
                "Extra Project - offline note taker | Jan 2026\n- Built CLI note search.\n\nACHIEVEMENTS",
            )
            val = EvidenceValidator({r["name"]: r["path"] for r in repos2}, extra_resume, jd2, {b["repo"]: b for b in builds2})
            ana = analyze_candidate(extra_resume, repos2, jd2, builds2, val)
            self.assertEqual(len(ana.projects), 3)
            self.assertIsNone(ana.projects[2]["repo"])

            def fake_llm(_msgs, _mt):
                return json.dumps(
                    {
                        "overview": "Java project analyzed.",
                        "relevance": "Relevant to backend engineering.",
                        "relevance_score": 82,
                        "claims": [
                            {
                                "claim": "Greedy settlement that needs at most n-1 payments for n people, with amounts kept as integer paise so that balances always add up to zero.",
                                "status": "verified",
                                "evidence": [{"type": "code", "repo": "splitkar", "path": "README.md", "start_line": 1, "end_line": 3}],
                            }
                        ],
                        "statements": [
                            {
                                "text": "Confirmed repository readme.",
                                "evidence": [{"type": "code", "repo": "splitkar", "path": "README.md", "start_line": 1, "end_line": 3}],
                            }
                        ],
                        "seed_questions": [
                            {
                                "area": "ownership",
                                "question": "How did you verify integer paise settlement?",
                                "reason": "Verify ownership of settlement logic.",
                                "evidence": [{"type": "code", "repo": "splitkar", "path": "README.md", "start_line": 1, "end_line": 3}],
                            }
                        ],
                    }
                )

            llm = LocalLLM(LLMConfig(model_path=None), backend_fn=fake_llm)
            bundle = build_interview_plan(ana, val, llm=llm)
            self.assertEqual(len(bundle.brief["projects"]), 3)
            unmatched = [p for p in bundle.brief["projects"] if p["repo"] is None][0]
            self.assertEqual(unmatched["build_status"], "unknown")
            self.assertEqual(unmatched["statements"], [])


if __name__ == "__main__":
    unittest.main()
