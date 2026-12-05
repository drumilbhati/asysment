"""Unit tests for Phase 5 stateless candidate ranker."""

import os
import unittest

from interviewer.copilot import MyCopilot
from interviewer.llm import LLMConfig, LocalLLM
from interviewer.ranker import rank_candidates

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANKING_JD = os.path.join(REPO_ROOT, "src", "ranking", "job_description.md")


def _fake_report(
    verdict: str,
    *,
    prog_lvl: int | None = None,
    http_lvl: int | None = None,
    own_lvl: int | None = None,
    extra_projects: int = 0,
    summary_fluff: str = "",
):
    ev = [{"type": "code", "repo": "r1", "path": "main.py", "start_line": 1, "end_line": 3}, {"type": "answer", "turn": 1, "quote": "q"}]
    projects = [{"name": "P1", "repo": "r1", "verdict": verdict, "evidence": ev}]
    for i in range(extra_projects):
        projects.append({"name": f"Extra{i}", "repo": None, "verdict": "Inconclusive", "evidence": []})
    return {
        "verdict": verdict,
        "evidence": ev,
        "summary": summary_fluff or f"Summary {verdict}",
        "projects": projects,
        "skills": {
            "ownership": {"level": own_lvl, "evidence": ev if own_lvl else []},
            "understanding": {"level": 2 if own_lvl else None, "evidence": ev if own_lvl else []},
            "design_reasoning": {"level": None, "evidence": []},
        },
        "job_fit": [
            {
                "requirement": "Programming: you have written a complete program or service on your own, in any language, organised in more than one file.",
                "level": prog_lvl,
                "evidence": ev if prog_lvl else [],
            },
            {
                "requirement": "Experience with an HTTP API, as its author or as its user.",
                "level": http_lvl,
                "evidence": ev if http_lvl else [],
            },
        ],
        "heuristics": [],
    }


class TestPhase5Ranker(unittest.TestCase):
    def test_strict_tiers_and_inconclusive_uncertainty_note(self):
        reports = [
            {"candidate": "c_not", "report": _fake_report("Not Author", prog_lvl=4, http_lvl=4, own_lvl=1)},
            {"candidate": "c_inc", "report": _fake_report("Inconclusive", prog_lvl=4, http_lvl=4, own_lvl=3)},
            {"candidate": "c_auth_low", "report": _fake_report("Author", prog_lvl=1, http_lvl=1, own_lvl=1)},
            {"candidate": "c_auth_high", "report": _fake_report("Author", prog_lvl=4, http_lvl=2, own_lvl=3)},
        ]
        res = rank_candidates({"path": RANKING_JD}, reports)
        order = [r["candidate"] for r in res["ranking"]]
        self.assertEqual(order, ["c_auth_high", "c_auth_low", "c_inc", "c_not"])
        inc_reason = res["ranking"][2]["reason"]
        self.assertIn("Uncertainty matters", inc_reason)
        self.assertNotIn("\n", inc_reason)

    def test_must_have_weight_and_fluff_immunity_and_order_invariance(self):
        # c_must has L3 on Must-Have (Programming) vs c_nice having L3 on Nice-to-Have (HTTP API) + lots of fluff
        c_must = {"candidate": "c_must", "report": _fake_report("Author", prog_lvl=3, http_lvl=1, own_lvl=2)}
        c_nice = {
            "candidate": "c_nice",
            "report": _fake_report(
                "Author",
                prog_lvl=1,
                http_lvl=3,
                own_lvl=2,
                extra_projects=5,
                summary_fluff="Very fluent articulate summary " * 40,
            ),
        }
        r1 = rank_candidates({"path": RANKING_JD}, [c_nice, c_must])
        r2 = rank_candidates({"path": RANKING_JD}, [c_must, c_nice])
        self.assertEqual([x["candidate"] for x in r1["ranking"]], ["c_must", "c_nice"])
        self.assertEqual(r1, r2)

    def test_llm_polished_reasons_stay_single_line_and_keep_order(self):
        reports = [
            {"candidate": "a", "report": _fake_report("Author", prog_lvl=3, own_lvl=2)},
            {"candidate": "b", "report": _fake_report("Inconclusive", prog_lvl=2, own_lvl=1)},
        ]
        llm = LocalLLM(
            LLMConfig(model_path=None),
            backend_fn=lambda _m, _t: (
                '{"reasons": ['
                '{"candidate": "a", "reason": "Verified Author\nwith L3 Programming."}, '
                '{"candidate": "b", "reason": "Inconclusive tier above Not Author due to unverified ownership."}'
                "]}"
            ),
        )
        cop = MyCopilot(llm=llm)
        res = cop.rank({"path": RANKING_JD}, reports)
        self.assertEqual([x["candidate"] for x in res["ranking"]], ["a", "b"])
        self.assertNotIn("\n", res["ranking"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
