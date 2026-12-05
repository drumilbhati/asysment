"""Unit tests for Phase 7 optional bonus public sourcing pipeline & offline isolation."""

import os
import unittest

from interviewer import copilot
from interviewer.sourcing import parse_and_gate_jd, source_and_verify_candidates

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestPhase7Sourcing(unittest.TestCase):
    def test_vague_jd_refused(self):
        vague = "Looking for a passionate rockstar developer and fast learner to build cool things!"
        res = parse_and_gate_jd(vague)
        self.assertEqual(res["status"], "refused")
        self.assertIn("too vague", res["reason"].lower())

    def test_concrete_jd_accepted_and_split(self):
        jd = (
            "## Requirements\n"
            "Must have:\n"
            "- Python backend services and SQL database queries.\n"
            "- Automated unittest or pytest coverage.\n"
            "Nice to have:\n"
            "- Docker container packaging.\n"
        )
        res = parse_and_gate_jd(jd)
        self.assertEqual(res["status"], "accepted")
        self.assertGreaterEqual(len(res["must_have"]), 2)
        self.assertGreaterEqual(len(res["good_to_have"]), 1)

    def test_mocked_github_sourcing_and_verification(self):
        def fake_fetch(url: str):
            if "/search/repositories" in url:
                return {
                    "items": [
                        {
                            "full_name": "alice/py-wal-store",
                            "name": "py-wal-store",
                            "description": "Python SQLite WAL storage engine with unittest suite",
                            "language": "Python",
                            "topics": ["python", "sqlite", "testing"],
                            "fork": False,
                            "html_url": "https://github.com/alice/py-wal-store",
                            "owner": {"login": "alice", "html_url": "https://github.com/alice"},
                        },
                        {
                            "full_name": "bob/forked-repo",
                            "name": "forked-repo",
                            "description": "Python fork",
                            "language": "Python",
                            "topics": [],
                            "fork": True,
                            "html_url": "https://github.com/bob/forked-repo",
                            "owner": {"login": "bob", "html_url": "https://github.com/bob"},
                        },
                    ]
                }
            if "/repos/alice/py-wal-store/commits" in url:
                return [
                    {"author": {"login": "alice"}, "commit": {"author": {"name": "Alice", "date": f"2026-06-0{d}T10:00:00Z"}}}
                    for d in (1, 2, 4, 6)
                ]
            if "/repos/alice/py-wal-store/contents" in url:
                return [{"name": "wal.py"}, {"name": "tests"}, {"name": "README.md"}]
            if "/users/alice" in url:
                return {"html_url": "https://github.com/alice", "public_repos": 12}
            if "/repos/bob/forked-repo/commits" in url:
                return [{"author": {"login": "someone_else"}, "commit": {"author": {"name": "Other", "date": "2026-06-01T10:00:00Z"}}}]
            if "/repos/bob/forked-repo/contents" in url:
                return [{"name": "README.md"}]
            if "/users/bob" in url:
                return {"html_url": "https://github.com/bob", "public_repos": 1}
            raise AssertionError(f"Unexpected URL: {url}")

        jd = "Must have:\n- Python systems programming and SQLite storage\n- Unit testing\n"
        out = source_and_verify_candidates(jd, max_candidates=5, fetcher=fake_fetch)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(len(out["candidates"]), 2)
        self.assertEqual(out["candidates"][0]["username"], "alice")
        self.assertEqual(out["candidates"][0]["verification_status"], "verified")
        self.assertEqual(out["candidates"][1]["username"], "bob")
        self.assertEqual(out["candidates"][1]["verification_status"], "rejected")

    def test_offline_isolation(self):
        # Verify core copilot does not import interviewer.sourcing
        src_path = os.path.join(REPO_ROOT, "interviewer", "copilot.py")
        with open(src_path, "r", encoding="utf-8") as fh:
            code = fh.read()
        self.assertNotIn("sourcing", code)
        self.assertTrue(hasattr(copilot, "MyCopilot"))


if __name__ == "__main__":
    unittest.main()
