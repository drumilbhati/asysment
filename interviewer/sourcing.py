"""Optional bonus sourcing pipeline (standalone; internet-enabled; never imported by copilot.py)."""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

from .llm import LocalLLM

_CONCRETE_TECH_VOCAB = {
    "python", "java", "javascript", "typescript", "c++", "cpp", "rust", "go", "golang", "sql",
    "postgresql", "postgres", "sqlite", "mysql", "redis", "mongodb", "kafka", "docker", "kubernetes",
    "fastapi", "flask", "django", "react", "node", "nodejs", "express", "spring", "pytorch", "tensorflow",
    "rest", "graphql", "grpc", "http", "etl", "pipeline", "database", "storage", "wal", "raft",
    "compiler", "linux", "git", "testing", "unittest", "pytest", "junit", "ci", "benchmark",
    "distributed", "concurrency", "asyncio", "cache", "indexing", "search", "cli", "backend", "frontend",
}
_VAGUE_BUZZWORDS = {"rockstar", "ninja", "guru", "passionate", "fast learner", "self-starter", "synergy"}

_TEST_INDICATORS = re.compile(r"(?:^|/)(?:tests?|spec|__tests__|\.github)|(?:test_|_test\.|\.test\.|\.spec\.)", re.I)


def _extract_concrete_terms(jd_text: str) -> list[str]:
    low = (jd_text or "").lower()
    found: list[str] = []
    for term in sorted(_CONCRETE_TECH_VOCAB):
        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", low):
            found.append(term)
    return found


def parse_and_gate_jd(jd_text: str, llm: Optional[LocalLLM] = None) -> dict[str, Any]:
    """Refuse overly vague JDs (<2 concrete technical skills/domains) or extract must/good-to-have."""
    concrete_terms = _extract_concrete_terms(jd_text)
    if len(concrete_terms) < 2:
        return {
            "status": "refused",
            "reason": (
                f"Job description is too vague to source reliably: detected only {len(concrete_terms)} "
                "concrete technical skill/domain(s) (minimum required: 2)."
            ),
            "concrete_terms": concrete_terms,
            "must_have": [],
            "good_to_have": [],
        }

    if llm is not None:
        try:
            res = llm.generate_json(
                system_prompt=(
                    "Extract concrete technical requirements from this job description into 'must_have' "
                    "and 'good_to_have' lists of short requirement strings. If the JD has fewer than 2 "
                    "concrete technical skills/domains, set status='refused' with a reason. "
                    "Return JSON: {\"status\": \"accepted\"|\"refused\", \"reason\": \"...\", "
                    "\"must_have\": [...], \"good_to_have\": [...]}."
                ),
                user_prompt=jd_text[:3000],
                required_keys=("status", "reason", "must_have", "good_to_have"),
                max_tokens=360,
            )
            if res.get("status") == "refused":
                return {
                    "status": "refused",
                    "reason": str(res.get("reason", "JD is too vague.")),
                    "concrete_terms": concrete_terms,
                    "must_have": [],
                    "good_to_have": [],
                }
            mh = [str(x).strip() for x in res.get("must_have", []) if str(x).strip()]
            gh = [str(x).strip() for x in res.get("good_to_have", []) if str(x).strip()]
            if mh:
                return {
                    "status": "accepted",
                    "reason": str(res.get("reason", "Extracted structured requirements.")),
                    "concrete_terms": concrete_terms,
                    "must_have": mh,
                    "good_to_have": gh,
                }
        except Exception:  # noqa: BLE001
            pass

    # Deterministic partition using headings / cues
    must_have: list[str] = []
    good_to_have: list[str] = []
    bucket = "must"
    for line in (jd_text or "").splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if any(k in low for k in ("nice to have", "nice-to-have", "good to have", "bonus", "preferred")):
            bucket = "good"
            continue
        if any(k in low for k in ("must have", "must-have", "required", "requirements")):
            bucket = "must"
            continue
        m = re.match(r"^[-*\u2022]\s+(\S.*)", stripped)
        if m:
            item = m.group(1).strip()
            if _extract_concrete_terms(item):
                if bucket == "good":
                    good_to_have.append(item)
                else:
                    must_have.append(item)

    if not must_have:
        split_idx = max(2, (len(concrete_terms) + 1) // 2)
        must_have = concrete_terms[:split_idx]
        good_to_have = concrete_terms[split_idx:]

    return {
        "status": "accepted",
        "reason": f"Accepted JD with {len(concrete_terms)} concrete technical skills/domains.",
        "concrete_terms": concrete_terms,
        "must_have": must_have,
        "good_to_have": good_to_have,
    }


def _github_get_json(url: str, token: Optional[str] = None) -> Any:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "ai-interviewer-bonus-sourcer/1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def verify_github_candidate(
    repo_item: dict[str, Any],
    commits: list[dict[str, Any]],
    contents: list[dict[str, Any]],
    user_profile: dict[str, Any],
    must_have: list[str],
    good_to_have: list[str],
) -> dict[str, Any]:
    """Verify authenticity, owner commit activity, tests, and requirement alignment."""
    owner_login = str((repo_item.get("owner") or {}).get("login", "")).lower()
    is_fork = bool(repo_item.get("fork"))

    total_commits = len(commits)
    owner_commits = 0
    commit_dates: set[str] = set()
    for c in commits:
        c_author = str((c.get("author") or {}).get("login") or "").lower()
        c_name = str(((c.get("commit") or {}).get("author") or {}).get("name") or "").lower()
        c_date = str(((c.get("commit") or {}).get("author") or {}).get("date") or "")[:10]
        if c_date:
            commit_dates.add(c_date)
        if owner_login and (c_author == owner_login or owner_login in c_name):
            owner_commits += 1

    owner_share = round(owner_commits / max(1, total_commits), 3)
    file_names = [str(f.get("name", "")) for f in contents if isinstance(f, dict)]
    has_tests = any(_TEST_INDICATORS.search(fn) for fn in file_names)

    blob_text = " ".join(
        [
            str(repo_item.get("name", "")),
            str(repo_item.get("description") or ""),
            str(repo_item.get("language") or ""),
            " ".join(repo_item.get("topics") or []),
            " ".join(file_names),
        ]
    ).lower()
    matched_must = [req for req in must_have if any(tok in blob_text for tok in _extract_concrete_terms(req) or [req.lower()])]
    matched_good = [req for req in good_to_have if any(tok in blob_text for tok in _extract_concrete_terms(req) or [req.lower()])]

    issues: list[str] = []
    if is_fork:
        issues.append("repository is a fork")
    if owner_commits < 3:
        issues.append(f"low owner commit count ({owner_commits})")
    if owner_share < 0.30:
        issues.append(f"low owner commit share ({owner_share})")
    if len(commit_dates) < 2 and total_commits >= 2:
        issues.append("all sampled commits landed on a single day")
    if not has_tests:
        issues.append("no automated test directory/files detected at root")

    if not is_fork and owner_commits >= 3 and owner_share >= 0.40 and len(matched_must) >= 1:
        status = "verified" if has_tests else "partial"
    else:
        status = "rejected" if (is_fork or owner_commits == 0) else "partial"

    return {
        "username": (repo_item.get("owner") or {}).get("login"),
        "profile_url": user_profile.get("html_url") or (repo_item.get("owner") or {}).get("html_url"),
        "repo_name": repo_item.get("full_name"),
        "repo_url": repo_item.get("html_url"),
        "verification_status": status,
        "matched_must_have": matched_must,
        "matched_good_to_have": matched_good,
        "signals": {
            "is_fork": is_fork,
            "sampled_commits": total_commits,
            "owner_commits": owner_commits,
            "owner_commit_share": owner_share,
            "active_days": len(commit_dates),
            "has_tests": has_tests,
            "public_repos": user_profile.get("public_repos"),
        },
        "concerns": issues,
        "outreach_reason": (
            f"Original non-fork repo {repo_item.get('full_name')} with {owner_commits}/{total_commits} "
            f"owner commits across {len(commit_dates)} day(s); matches {len(matched_must)} must-have(s)."
        ),
    }


def source_and_verify_candidates(
    jd_text: str,
    *,
    max_candidates: int = 5,
    llm: Optional[LocalLLM] = None,
    fetcher: Optional[Callable[[str], Any]] = None,
) -> dict[str, Any]:
    """Run JD vagueness check, search public GitHub repos, and verify each candidate."""
    parsed = parse_and_gate_jd(jd_text, llm=llm)
    if parsed["status"] == "refused":
        return {"status": "refused", "reason": parsed["reason"], "requirements": parsed, "candidates": []}

    token = os.environ.get("GITHUB_TOKEN")
    fetch = fetcher or (lambda url: _github_get_json(url, token=token))

    terms = parsed["concrete_terms"][:4]
    query = " ".join(terms) + " fork:false archived:false"
    search_url = (
        "https://api.github.com/search/repositories?q="
        + urllib.parse.quote(query)
        + f"&sort=updated&order=desc&per_page={max(5, max_candidates * 2)}"
    )
    search_res = fetch(search_url)
    items = search_res.get("items", []) if isinstance(search_res, dict) else []

    candidates: list[dict[str, Any]] = []
    seen_owners: set[str] = set()
    for item in items:
        if len(candidates) >= max_candidates:
            break
        full_name = item.get("full_name")
        owner = (item.get("owner") or {}).get("login")
        if not full_name or not owner or owner.lower() in seen_owners:
            continue
        seen_owners.add(owner.lower())
        try:
            commits = fetch(f"https://api.github.com/repos/{full_name}/commits?per_page=30")
            contents = fetch(f"https://api.github.com/repos/{full_name}/contents")
            profile = fetch(f"https://api.github.com/users/{owner}")
        except (urllib.error.URLError, TimeoutError, ValueError):
            continue
        verified = verify_github_candidate(
            item,
            commits if isinstance(commits, list) else [],
            contents if isinstance(contents, list) else [],
            profile if isinstance(profile, dict) else {},
            parsed["must_have"],
            parsed["good_to_have"],
        )
        candidates.append(verified)

    # Sort verified first, then partial, then rejected
    tier = {"verified": 2, "partial": 1, "rejected": 0}
    candidates.sort(key=lambda c: (-tier.get(c["verification_status"], 0), -len(c["matched_must_have"]), str(c["username"])))
    return {"status": "ok", "requirements": parsed, "candidates": candidates}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bonus public GitHub candidate sourcing & verification pipeline.")
    parser.add_argument("--jd", required=True, help="Path to job description markdown/text file.")
    parser.add_argument("--max", type=int, default=5, help="Maximum candidates to evaluate.")
    args = parser.parse_args()
    with open(args.jd, "r", encoding="utf-8") as fh:
        jd_text = fh.read()
    out = source_and_verify_candidates(jd_text, max_candidates=args.max)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
