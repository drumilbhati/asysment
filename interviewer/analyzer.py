"""Deterministic resume/JD parser, git forensics, attribution, and codebase indexer."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import Any, Optional

from .evidence import EvidenceValidator
from .llm import LocalLLM
from .security import (
    CandidateIdentity,
    anonymize_git_authors,
    extract_candidate_identity,
    screen_untrusted_text,
    scrub_resume,
)

_BULLET_RE = re.compile(r"[-*\u2022][ \t]+(\S.*)")
_HEADING_RE = re.compile(r"(#+)[ \t]+(\S.*)")
_TITLE_END_RE = re.compile(r"\s+[-|\u2013\u2014]+(?:\s+|$)")
_SECTION_RE = re.compile(r"^([A-Z][A-Z\s/&]{2,})$")
_URL_RE = re.compile(r"https?://[^\s)>\]\"']+")

_SOURCE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp",
    ".go", ".rs", ".rb", ".php", ".cs", ".kt", ".swift", ".sql", ".sh",
}
_TEST_HINT_RE = re.compile(r"(?:^|/)(?:tests?|spec|__tests__)/|(?:test_|_test\.|\.test\.|\.spec\.)", re.I)
_SKIP_FILE_RE = re.compile(r"(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|\.min\.js|\.map)$", re.I)


def read_text(path: str) -> str:
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


def has_text(value: str) -> bool:
    return re.search(r"\S", value) is not None


def _git(repo_path: str, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", repo_path, "--literal-pathspecs", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout


def bullet_text(line: str) -> Optional[str]:
    match = _BULLET_RE.fullmatch(line.strip())
    return match.group(1) if match else None


def bullet_items(lines: list[str]) -> list[str]:
    items: list[str] = []
    wrapped = False
    for line in lines:
        if bullet_text(line) is not None:
            items.append(line.strip())
            wrapped = True
        elif wrapped and line[:1] in (" ", "\t") and has_text(line):
            items[-1] += " " + line.strip()
        else:
            wrapped = False
    return items


def extract_jd_requirements(job_text: str) -> list[dict[str, str]]:
    """Extract requirement bullets from job_description.md while keeping exact raw quotes."""
    job_lines = job_text.splitlines()
    section: list[str] = []
    level: Optional[int] = None
    has_section = False
    for line in job_lines:
        heading = _HEADING_RE.fullmatch(line.strip())
        if heading is not None:
            if level is not None and len(heading.group(1)) <= level:
                level = None
            if level is None and heading.group(2).lower().startswith("requirements"):
                level = len(heading.group(1))
                has_section = True
            section.append("")
        elif level is not None:
            section.append(line)
    raw_items = bullet_items(section if has_section else job_lines)
    return [{"text": bullet_text(raw) or raw, "quote": raw} for raw in raw_items]


def extract_resume_projects(resume_text: str, repos: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Extract resume projects, matching each to its repository when present."""
    lines = resume_text.splitlines()
    matched_indices: set[int] = set()
    used_repos: set[str] = set()
    projects: list[dict[str, Any]] = []

    def _collect_bullets(start_idx: int) -> list[str]:
        below: list[str] = []
        for following in lines[start_idx + 1 :]:
            wrapped = bool(below) and following[:1] in (" ", "\t") and has_text(following)
            if bullet_text(following) is None and not wrapped:
                break
            below.append(following)
        return bullet_items(below)

    # 1. Match repos by URL in resume
    for repo in repos:
        link_re = re.compile(re.escape(repo["url"]) + r"(?![\w-])")
        found = False
        for idx, line in enumerate(lines):
            match = link_re.search(line)
            if match is None:
                continue
            title = line[: match.start()].strip()
            if not title and idx > 0:
                title = lines[idx - 1].strip()
                matched_indices.add(idx - 1)
            matched_indices.add(idx)
            name = _TITLE_END_RE.split(title)[0].strip(" \t:(") or repo["name"]
            claims = _collect_bullets(idx)
            projects.append(
                {
                    "name": name,
                    "repo": repo["name"],
                    "repo_path": repo["path"],
                    "claims": [{"text": bullet_text(c) or c, "quote": c} for c in claims],
                }
            )
            used_repos.add(repo["name"])
            found = True
            break
        if not found:
            # Fallback match by repository name mention in resume
            name_re = re.compile(rf"\b{re.escape(repo['name'])}\b", re.I)
            for idx, line in enumerate(lines):
                if idx in matched_indices:
                    continue
                if name_re.search(line):
                    matched_indices.add(idx)
                    name = _TITLE_END_RE.split(line.strip())[0].strip(" \t:(") or repo["name"]
                    claims = _collect_bullets(idx)
                    projects.append(
                        {
                            "name": name,
                            "repo": repo["name"],
                            "repo_path": repo["path"],
                            "claims": [{"text": bullet_text(c) or c, "quote": c} for c in claims],
                        }
                    )
                    used_repos.add(repo["name"])
                    found = True
                    break
        if not found:
            projects.append(
                {
                    "name": repo["name"],
                    "repo": repo["name"],
                    "repo_path": repo["path"],
                    "claims": [],
                }
            )
            used_repos.add(repo["name"])

    # 2. Detect any extra project listed under PROJECTS with no repository link
    in_projects = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        sec = _SECTION_RE.match(stripped)
        if sec:
            in_projects = stripped.startswith("PROJECT")
            continue
        if not in_projects or not stripped or idx in matched_indices:
            continue
        if bullet_text(line) is not None or line[:1] in (" ", "\t"):
            continue
        if _URL_RE.match(stripped):
            continue
        # Project header line without an already-matched repo
        next_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
        if idx + 1 in matched_indices:
            continue
        bullet_start = idx + 1 if _URL_RE.match(next_line) else idx
        claims = _collect_bullets(bullet_start)
        if claims:
            title = _TITLE_END_RE.split(stripped)[0].strip(" \t:(")
            if title and not any(title.lower() == p["name"].lower() for p in projects):
                projects.append(
                    {
                        "name": title,
                        "repo": None,
                        "repo_path": None,
                        "claims": [{"text": bullet_text(c) or c, "quote": c} for c in claims],
                    }
                )

    # Deduplicate project names
    seen_names: set[str] = set()
    for proj in projects:
        base = proj["name"]
        if base in seen_names:
            suffix = proj["repo"] or "extra"
            proj["name"] = f"{base} ({suffix})"
        seen_names.add(proj["name"])

    return projects


@dataclass
class CommitRecord:
    sha: str
    parents: list[str]
    author_label: str
    timestamp: int
    subject: str
    added_lines: int
    deleted_lines: int
    files: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class CodeChunk:
    repo: str
    path: str
    start_line: int
    end_line: int
    text: str
    tokens: set[str] = field(default_factory=set)


@dataclass
class RepoAnalysis:
    repo_name: str
    repo_path: str
    files: list[str]
    source_files: list[str]
    test_files: list[str]
    total_lines: int
    commits: list[CommitRecord]
    author_summary: dict[str, dict[str, Any]]
    file_ownership: dict[str, dict[str, int]]
    build_info: dict[str, Any]
    heuristics: list[dict[str, Any]]
    ownership_flags: list[str]
    injection_flags: list[str]
    context_bundle: str
    chunks: list[CodeChunk]
    default_evidence: list[dict[str, Any]]


@dataclass
class CandidateAnalysis:
    scrubbed_resume: str
    identity: CandidateIdentity
    requirements: list[dict[str, str]]
    projects: list[dict[str, Any]]
    repo_analyses: dict[str, RepoAnalysis]
    injection_flags: list[str]

    def search_chunks(self, query: str, repo_name: Optional[str] = None, top_k: int = 4) -> list[CodeChunk]:
        """Fast lexical search over pre-indexed code chunks for Phase 3 live turns."""
        q_tokens = set(re.findall(r"[a-z0-9_]{2,}", (query or "").lower()))
        if not q_tokens:
            return []
        scored: list[tuple[float, CodeChunk]] = []
        repos_to_search = [repo_name] if repo_name and repo_name in self.repo_analyses else list(self.repo_analyses)
        for rname in repos_to_search:
            for chunk in self.repo_analyses[rname].chunks:
                overlap = len(q_tokens & chunk.tokens)
                if overlap == 0:
                    continue
                path_bonus = sum(1.5 for tok in q_tokens if tok in chunk.path.lower())
                score = overlap + path_bonus
                scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].repo, item[1].path, item[1].start_line))
        return [chunk for _score, chunk in scored[:top_k]]


def _parse_commits(
    repo_path: str,
    identity: CandidateIdentity,
    llm: Optional[LocalLLM] = None,
) -> tuple[list[CommitRecord], list[str]]:
    raw = _git(
        repo_path,
        "log",
        "main",
        "--numstat",
        "--format=__COMMIT__%n%H%n%P%n%an%n%ae%n%at%n%s",
    ).decode("utf-8", "replace")

    blocks = [b for b in raw.split("__COMMIT__\n") if b.strip()]
    raw_records: list[dict[str, Any]] = []
    authors: list[tuple[str, str]] = []
    for block in blocks:
        lines = block.splitlines()
        if len(lines) < 6:
            continue
        sha, parents_s, aname, aemail, ts_s, subject = lines[:6]
        authors.append((aname, aemail))
        files: dict[str, tuple[int, int]] = {}
        added_total = 0
        deleted_total = 0
        for stat_line in lines[6:]:
            parts = stat_line.split("\t")
            if len(parts) != 3:
                continue
            add_s, del_s, fpath = parts
            add_n = int(add_s) if add_s.isdigit() else 0
            del_n = int(del_s) if del_s.isdigit() else 0
            files[fpath] = (add_n, del_n)
            added_total += add_n
            deleted_total += del_n
        raw_records.append(
            {
                "sha": sha.strip().lower(),
                "parents": [p for p in parents_s.split() if p],
                "aname": aname,
                "aemail": aemail,
                "ts": int(ts_s) if ts_s.strip().isdigit() else 0,
                "subject": subject.strip(),
                "added": added_total,
                "deleted": deleted_total,
                "files": files,
            }
        )

    author_map = anonymize_git_authors(authors, identity)
    injection_flags: list[str] = []
    commits: list[CommitRecord] = []
    for rec in raw_records:
        screened = screen_untrusted_text(rec["subject"], source="commit_message", llm=llm)
        if screened.confirmed_injection:
            injection_flags.append(f"commit {rec['sha'][:7]}: {screened.matched_patterns}")
        commits.append(
            CommitRecord(
                sha=rec["sha"],
                parents=rec["parents"],
                author_label=author_map[(rec["aname"], rec["aemail"])],
                timestamp=rec["ts"],
                subject=screened.sanitized_text,
                added_lines=rec["added"],
                deleted_lines=rec["deleted"],
                files=rec["files"],
            )
        )
    return commits, injection_flags


def _compute_repo_heuristics(
    repo_name: str,
    total_lines: int,
    commits: list[CommitRecord],
    author_summary: dict[str, dict[str, Any]],
    build_info: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    commit_count = len(commits)
    total_added = sum(c.added_lines for c in commits)
    max_commit_added = max((c.added_lines for c in commits), default=0)
    bulk_ratio = round(max_commit_added / max(1, total_added), 4)

    # Burstiness: max share of commits inside any 15-minute (900s) window
    timestamps = sorted(c.timestamp for c in commits if c.timestamp > 0)
    max_in_window = 0
    left = 0
    for right, ts in enumerate(timestamps):
        while ts - timestamps[left] > 900:
            left += 1
        max_in_window = max(max_in_window, right - left + 1)
    burst_ratio = round(max_in_window / max(1, len(timestamps)), 4)

    cand_added = author_summary.get("[CANDIDATE]", {}).get("added_lines", 0)
    cand_share = round(cand_added / max(1, total_added), 4)
    is_multi_author = len(author_summary) > 1

    build_ok = build_info.get("status") == "success" and build_info.get("run_exit_code") in (None, 0)

    flags: list[str] = []
    if commit_count < 3 and total_lines > 100:
        flags.append("low_commit_count")
    if bulk_ratio > 0.85 and total_added > 200:
        flags.append("bulk_commit_spike")
    if commit_count >= 4 and burst_ratio > 0.85:
        flags.append("timestamp_burst")
    if cand_added == 0 or (is_multi_author and cand_share < 0.20):
        flags.append("low_candidate_line_share")
    if not build_ok:
        flags.append("build_or_run_failure")

    heuristics = [
        {
            "name": f"[{repo_name}] commit_count_on_main",
            "raw_value": commit_count,
            "threshold": 3,
            "verdict": (
                "Anomalous: fewer than 3 commits on a >100-line repo (ownership penalty applied)."
                if "low_commit_count" in flags
                else "Normal incremental commit count."
            ),
            "source": "Incremental personal projects typically contain >=3 commits across development; <=2 commits on >100 lines indicates bulk upload risk.",
        },
        {
            "name": f"[{repo_name}] bulk_commit_ratio",
            "raw_value": bulk_ratio,
            "threshold": 0.85,
            "verdict": (
                "Anomalous: >85% of added lines landed in a single commit (ownership penalty applied)."
                if "bulk_commit_spike" in flags
                else "Normal line distribution across commits."
            ),
            "source": "Threshold 0.85 separates staged feature development from single-dump uploads (>85% code in one commit).",
        },
        {
            "name": f"[{repo_name}] timestamp_burst_ratio",
            "raw_value": burst_ratio,
            "threshold": 0.85,
            "verdict": (
                "Anomalous: >85% of commits occurred within one 15-minute window (ownership penalty applied)."
                if "timestamp_burst" in flags
                else "Normal commit cadence over time."
            ),
            "source": "Threshold 0.85 over 4+ commits flags scripted or backdated history creation in a 15-minute burst.",
        },
        {
            "name": f"[{repo_name}] candidate_line_share",
            "raw_value": cand_share,
            "threshold": 0.20 if is_multi_author else 0.50,
            "verdict": (
                "Anomalous: [CANDIDATE] authored <20% of lines or zero matched commits (ownership penalty applied)."
                if "low_candidate_line_share" in flags
                else "Substantial line share authored by [CANDIDATE]."
            ),
            "source": "Team repos require >=20% matched line contribution (and solo repos >=50%) to support broad ownership claims.",
        },
        {
            "name": f"[{repo_name}] build_and_run_health",
            "raw_value": 0 if build_ok else 1,
            "threshold": 0,
            "verdict": (
                "Failing: build_exit_code or run_exit_code is non-zero."
                if not build_ok
                else "Healthy: both build and run steps succeeded with exit code 0."
            ),
            "source": "Binary threshold (0 failures) checks both compilation and test/runtime execution.",
        },
    ]
    return heuristics, flags


def _build_chunks(
    repo_name: str,
    files_lines: dict[str, list[str]],
    window: int = 40,
    stride: int = 30,
) -> list[CodeChunk]:
    chunks: list[CodeChunk] = []
    for path, lines in files_lines.items():
        if not lines:
            continue
        start = 1
        while start <= len(lines):
            end = min(len(lines), start + window - 1)
            raw_slice = "\n".join(lines[start - 1 : end])
            # Strip any prompt-injection lines before tokenizing so attacker buzzwords cannot match answers
            sanitized_lines = screen_untrusted_text(raw_slice, source=f"{repo_name}/{path}").sanitized_text.splitlines()
            snippet = "\n".join(
                f"{ln_no}: {sanitized_lines[idx] if idx < len(sanitized_lines) else ''}"
                for idx, ln_no in enumerate(range(start, end + 1))
            )
            tokens = set(re.findall(r"[a-z0-9_]{2,}", f"{path} {snippet}".lower()))
            chunks.append(CodeChunk(repo=repo_name, path=path, start_line=start, end_line=end, text=snippet, tokens=tokens))
            if end == len(lines):
                break
            start += stride
    return chunks


def analyze_candidate(
    resume_text: str,
    repos: list[dict[str, str]],
    job_description_text: str,
    build_results: list[dict[str, Any]],
    validator: EvidenceValidator,
    llm: Optional[LocalLLM] = None,
    top_n_files: int = 6,
    max_context_chars: int = 11000,
) -> CandidateAnalysis:
    """Perform deterministic parsing, git forensics, attribution, and code context extraction."""
    identity = extract_candidate_identity(resume_text, repos=repos)
    scrubbed_resume = scrub_resume(resume_text, repos=repos)
    requirements = extract_jd_requirements(job_description_text)
    projects = extract_resume_projects(resume_text, repos)
    builds_by_repo = {b["repo"]: b for b in build_results}

    repo_analyses: dict[str, RepoAnalysis] = {}
    all_injection_flags: list[str] = []

    for repo in repos:
        rname = repo["name"]
        rpath = repo["path"]
        all_files = validator.regular_files(rname)
        files_lines: dict[str, list[str]] = {}
        source_files: list[str] = []
        test_files: list[str] = []
        readme_files: list[str] = []
        total_lines = 0

        for fpath in all_files:
            if _SKIP_FILE_RE.search(fpath):
                continue
            lines = validator.file_lines(rname, fpath)
            files_lines[fpath] = lines
            total_lines += len(lines)
            low = fpath.lower()
            if "/" not in fpath and low.startswith("readme"):
                readme_files.append(fpath)
            elif _TEST_HINT_RE.search(fpath):
                test_files.append(fpath)
            elif os.path.splitext(low)[1] in _SOURCE_EXTS or "/" in fpath:
                source_files.append(fpath)

        commits, commit_inj = _parse_commits(rpath, identity, llm=llm)
        all_injection_flags.extend(f"[{rname}] {flag}" for flag in commit_inj)

        author_summary: dict[str, dict[str, Any]] = {}
        file_ownership: dict[str, dict[str, int]] = {}
        for c in commits:
            entry = author_summary.setdefault(
                c.author_label,
                {"commits": 0, "added_lines": 0, "deleted_lines": 0, "recent_subjects": []},
            )
            entry["commits"] += 1
            entry["added_lines"] += c.added_lines
            entry["deleted_lines"] += c.deleted_lines
            if len(entry["recent_subjects"]) < 5:
                entry["recent_subjects"].append(f"{c.sha[:7]}: {c.subject}")
            for fpath, (add_n, _del_n) in c.files.items():
                fo = file_ownership.setdefault(fpath, {})
                fo[c.author_label] = fo.get(c.author_label, 0) + add_n

        build_raw = builds_by_repo.get(rname, {})
        build_log_excerpt = ""
        run_out_excerpt = ""
        if build_raw.get("build_log_path"):
            try:
                build_log_excerpt = read_text(build_raw["build_log_path"])[:1200]
            except OSError:
                pass
        if build_raw.get("run_output_path"):
            try:
                run_out_excerpt = read_text(build_raw["run_output_path"])[:1200]
            except OSError:
                pass

        build_info = {
            "status": build_raw.get("status", "unknown"),
            "build_command": build_raw.get("build_command"),
            "build_exit_code": build_raw.get("build_exit_code"),
            "run_command": build_raw.get("run_command"),
            "run_exit_code": build_raw.get("run_exit_code"),
            "build_log_excerpt": build_log_excerpt,
            "run_output_excerpt": run_out_excerpt,
        }

        heuristics, own_flags = _compute_repo_heuristics(rname, total_lines, commits, author_summary, build_info)

        # Build context bundle: directory tree + sanitized README + top N largest source files
        sections: list[str] = []
        sections.append("DIRECTORY TREE:\n" + "\n".join(all_files[:120]))

        # Git authorship & commit summary
        auth_lines = [
            f"- {label}: {st['commits']} commits, +{st['added_lines']}/-{st['deleted_lines']} lines; "
            f"samples: {'; '.join(st['recent_subjects'][:3])}"
            for label, st in sorted(author_summary.items())
        ]
        sections.append("ANONYMIZED GIT AUTHORSHIP (main):\n" + ("\n".join(auth_lines) or "(no commits)"))

        if len(author_summary) > 1:
            own_lines = []
            for fpath in sorted(file_ownership)[:25]:
                breakdown = ", ".join(f"{lbl}:+{cnt}" for lbl, cnt in sorted(file_ownership[fpath].items()))
                own_lines.append(f"- {fpath}: {breakdown}")
            sections.append("PER-FILE AUTHORSHIP:\n" + "\n".join(own_lines))

        commit_log_lines = [
            f"- {c.sha[:7]} | {c.author_label} | +{c.added_lines}/-{c.deleted_lines} | {c.subject}"
            for c in commits[:15]
        ]
        sections.append("RECENT COMMITS:\n" + "\n".join(commit_log_lines))

        sections.append(
            f"BUILD & RUN:\nstatus={build_info['status']}, build_exit={build_info['build_exit_code']}, "
            f"run_exit={build_info['run_exit_code']}\n"
            f"build_log: {build_log_excerpt[:400]}\nrun_output: {run_out_excerpt[:400]}"
        )

        # Sanitized README
        for rfile in readme_files[:1]:
            raw_readme = "\n".join(files_lines[rfile])
            screened_rm = screen_untrusted_text(raw_readme, source=f"{rname}/{rfile}", llm=llm)
            if screened_rm.confirmed_injection:
                all_injection_flags.append(f"[{rname}/{rfile}] {screened_rm.matched_patterns}")
            sections.append(f"README ({rfile}):\n{screened_rm.sanitized_text[:1800]}")

        # Top N largest source files (with 1-indexed line numbers)
        ranked_sources = sorted(
            source_files or [f for f in all_files if f not in readme_files],
            key=lambda p: (-len(files_lines.get(p, [])), p),
        )[:top_n_files]

        budget_used = sum(len(s) for s in sections)
        remaining = max(1500, max_context_chars - budget_used)
        per_file_chars = max(700, remaining // max(1, len(ranked_sources)))

        for sf in ranked_sources:
            lines = files_lines.get(sf, [])
            numbered = "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines, 1))
            screened_src = screen_untrusted_text(numbered[:per_file_chars], source=f"{rname}/{sf}", llm=llm)
            if screened_src.confirmed_injection:
                all_injection_flags.append(f"[{rname}/{sf}] {screened_src.matched_patterns}")
            sections.append(f"FILE {sf} (1-{len(lines)}):\n{screened_src.sanitized_text}")

        context_bundle = "\n\n".join(sections)[:max_context_chars]

        # Default fallback evidence (valid commit + first lines of README/largest file)
        default_ev: list[dict[str, Any]] = []
        if commits:
            default_ev.append({"type": "commit", "repo": rname, "commit": commits[0].sha})
        first_file = (readme_files + ranked_sources + all_files)[0] if (readme_files or ranked_sources or all_files) else None
        if first_file and files_lines.get(first_file):
            default_ev.append(
                {
                    "type": "code",
                    "repo": rname,
                    "path": first_file,
                    "start_line": 1,
                    "end_line": min(len(files_lines[first_file]), 5),
                }
            )

        repo_analyses[rname] = RepoAnalysis(
            repo_name=rname,
            repo_path=rpath,
            files=all_files,
            source_files=source_files,
            test_files=test_files,
            total_lines=total_lines,
            commits=commits,
            author_summary=author_summary,
            file_ownership=file_ownership,
            build_info=build_info,
            heuristics=heuristics,
            ownership_flags=own_flags,
            injection_flags=commit_inj,
            context_bundle=context_bundle,
            chunks=_build_chunks(rname, files_lines),
            default_evidence=validator.validate_list(default_ev),
        )

    return CandidateAnalysis(
        scrubbed_resume=scrubbed_resume,
        identity=identity,
        requirements=requirements,
        projects=projects,
        repo_analyses=repo_analyses,
        injection_flags=all_injection_flags,
    )
