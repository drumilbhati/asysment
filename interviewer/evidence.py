"""Deterministic evidence validation, fuzzy snapping, and paired-evidence enforcement."""

from __future__ import annotations

import difflib
import json
import re
import subprocess
from typing import Any, Iterable, Optional

EVIDENCE_TYPES = ("code", "commit", "build", "answer", "resume", "job_description")
REPOSITORY_EVIDENCE = ("code", "commit", "build")

_SPACE_RUN_RE = re.compile(r"[ \t\r\n]+")
_HEX_COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")


def normalize_ws(text: str) -> str:
    """Normalize whitespace identically to src/harness/reference.py."""
    return _SPACE_RUN_RE.sub(" ", text).strip(" ")


def _read_text(path: str) -> str:
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


def _git(repo_path: str, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", repo_path, "--literal-pathspecs", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _best_line_match(query: str, lines: list[str], min_ratio: float = 0.48) -> Optional[str]:
    """Return the single line or sentence from `lines` most similar to `query`."""
    q_norm = normalize_ws(query)
    if not q_norm:
        return None
    q_tokens = set(re.findall(r"[a-z0-9_]+", q_norm.lower()))
    best_line: Optional[str] = None
    best_score = 0.0
    for raw_line in lines:
        cand = normalize_ws(raw_line)
        if not cand:
            continue
        if q_norm in cand:
            return cand
        c_tokens = set(re.findall(r"[a-z0-9_]+", cand.lower()))
        token_score = (len(q_tokens & c_tokens) / max(1, len(q_tokens | c_tokens))) if q_tokens else 0.0
        seq_score = difflib.SequenceMatcher(None, q_norm.lower(), cand.lower()).ratio()
        score = 0.55 * token_score + 0.45 * seq_score
        if score > best_score:
            best_score = score
            best_line = cand
    return best_line if best_score >= min_ratio else None


def _first_words(text: str, count: int = 12) -> Optional[str]:
    words = [w for w in _SPACE_RUN_RE.split(text.strip()) if w]
    return " ".join(words[:count]) if words else None


class EvidenceValidator:
    """Validates and snaps LLM-proposed citations against real repo/transcript sources."""

    def __init__(
        self,
        repos: dict[str, str],
        resume_text: str,
        job_description_text: str,
        build_results: Optional[dict[str, dict[str, Any]]] = None,
    ) -> None:
        self.repos = dict(repos)
        self.raw_resume_text = resume_text
        self.norm_resume_text = normalize_ws(resume_text)
        self.resume_lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]

        self.raw_jd_text = job_description_text
        self.norm_jd_text = normalize_ws(job_description_text)
        self.jd_lines = [ln.strip() for ln in job_description_text.splitlines() if ln.strip()]

        self.build_texts: dict[str, list[str]] = {}
        self.build_raw_lines: dict[str, list[str]] = {}
        for repo_name, result in (build_results or {}).items():
            texts: list[str] = []
            lines: list[str] = []
            for key in ("build_log_path", "run_output_path"):
                path = result.get(key)
                if path:
                    try:
                        raw = _read_text(path)
                        texts.append(normalize_ws(raw))
                        lines.extend(ln.strip() for ln in raw.splitlines() if ln.strip())
                    except OSError:
                        pass
            self.build_texts[repo_name] = texts
            self.build_raw_lines[repo_name] = lines

        self.answers: dict[int, str] = {}
        self._files_cache: dict[str, list[str]] = {}
        self._lines_cache: dict[tuple[str, str], list[str]] = {}
        self._commits_cache: dict[tuple[str, str], Optional[str]] = {}

    def record_answer(self, turn: int, answer: str) -> None:
        """Register a recorded candidate answer for `answer` evidence resolution."""
        self.answers[turn] = answer

    def regular_files(self, repo: str) -> list[str]:
        """List all regular files committed on `main` for `repo`."""
        if repo in self._files_cache:
            return self._files_cache[repo]
        repo_path = self.repos.get(repo)
        if not repo_path:
            return []
        proc = _git(repo_path, "ls-tree", "-r", "-z", "main")
        paths: list[str] = []
        if proc.returncode == 0:
            for entry in proc.stdout.split(b"\0"):
                if not entry:
                    continue
                meta, _tab, name = entry.partition(b"\t")
                if meta.split(b" ")[0] in (b"100644", b"100755"):
                    try:
                        paths.append(name.decode("utf-8"))
                    except UnicodeDecodeError:
                        pass
        self._files_cache[repo] = paths
        return paths

    def file_lines(self, repo: str, path: str) -> list[str]:
        """Return lines of `path` committed on `main` (1-indexed via list offset)."""
        key = (repo, path)
        if key in self._lines_cache:
            return self._lines_cache[key]
        repo_path = self.repos.get(repo)
        if not repo_path:
            return []
        proc = _git(repo_path, "cat-file", "blob", f"main:{path}")
        if proc.returncode != 0:
            return []
        raw_lines = proc.stdout.split(b"\n")
        if raw_lines and raw_lines[-1] == b"":
            raw_lines.pop()
        decoded = [ln.decode("utf-8", "replace") for ln in raw_lines]
        self._lines_cache[key] = decoded
        return decoded

    def snap_repo_path(self, repo: str, proposed_path: str) -> Optional[str]:
        """Resolve or snap a proposed file path to an existing regular file on `main`."""
        if not proposed_path or repo not in self.repos:
            return None
        clean = proposed_path.strip().lstrip("./")
        files = self.regular_files(repo)
        if clean in files:
            return clean
        lower_matches = [f for f in files if f.lower() == clean.lower()]
        if len(lower_matches) == 1:
            return lower_matches[0]
        suffix_matches = [f for f in files if f.endswith("/" + clean) or f == clean]
        if len(suffix_matches) == 1:
            return suffix_matches[0]
        base = clean.rsplit("/", 1)[-1].lower()
        base_matches = [f for f in files if f.rsplit("/", 1)[-1].lower() == base]
        if len(base_matches) == 1:
            return base_matches[0]
        return None

    def resolve_commit(self, repo: str, commit_id: str) -> Optional[str]:
        """Verify `commit_id` resolves to an ancestor of `main` and return full SHA."""
        if not isinstance(commit_id, str) or repo not in self.repos:
            return None
        clean = commit_id.strip().lower()
        if not _HEX_COMMIT_RE.fullmatch(clean):
            return None
        key = (repo, clean)
        if key in self._commits_cache:
            return self._commits_cache[key]
        repo_path = self.repos[repo]
        rev = _git(repo_path, "rev-parse", "--verify", "--quiet", f"{clean}^{{commit}}")
        full = rev.stdout.decode("ascii", "replace").strip().lower()
        if rev.returncode != 0 or not _HEX_COMMIT_RE.fullmatch(full):
            self._commits_cache[key] = None
            return None
        anc = _git(repo_path, "merge-base", "--is-ancestor", full, "main")
        resolved = full if anc.returncode == 0 else None
        self._commits_cache[key] = resolved
        return resolved

    def snap_code_lines(
        self,
        repo: str,
        path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        snippet: Optional[str] = None,
    ) -> Optional[tuple[int, int]]:
        """Snap or clamp `(start_line, end_line)` to valid 1-indexed bounds of `path`."""
        lines = self.file_lines(repo, path)
        total = len(lines)
        if total == 0:
            return None

        if snippet:
            snip_lines = [normalize_ws(ln) for ln in snippet.splitlines() if normalize_ws(ln)]
            if snip_lines:
                first_tok = snip_lines[0]
                for idx, line in enumerate(lines, 1):
                    if first_tok in normalize_ws(line):
                        span = min(total, idx + len(snip_lines) - 1)
                        return idx, span

        s = start_line if isinstance(start_line, int) and not isinstance(start_line, bool) else 1
        e = end_line if isinstance(end_line, int) and not isinstance(end_line, bool) else min(total, s + 9)
        if s > e:
            s, e = e, s
        s = max(1, min(s, total))
        e = max(s, min(e, total))
        return s, e

    def validate_or_snap(self, item: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Validate a single evidence dict, snapping minor mismatches or returning None."""
        if not isinstance(item, dict):
            return None
        kind = item.get("type")
        if kind == "code":
            repo = item.get("repo")
            if not isinstance(repo, str) or repo not in self.repos:
                return None
            snapped_path = self.snap_repo_path(repo, str(item.get("path", "")))
            if not snapped_path:
                return None
            span = self.snap_code_lines(
                repo,
                snapped_path,
                start_line=item.get("start_line"),
                end_line=item.get("end_line"),
                snippet=item.get("quote") or item.get("snippet"),
            )
            if span is None:
                return None
            return {
                "type": "code",
                "repo": repo,
                "path": snapped_path,
                "start_line": span[0],
                "end_line": span[1],
            }

        if kind == "commit":
            repo = item.get("repo")
            if not isinstance(repo, str) or repo not in self.repos:
                return None
            full_sha = self.resolve_commit(repo, str(item.get("commit", "")))
            if not full_sha:
                return None
            return {"type": "commit", "repo": repo, "commit": full_sha}

        if kind == "build":
            repo = item.get("repo")
            if not isinstance(repo, str) or repo not in self.repos:
                return None
            quote = item.get("quote")
            if not isinstance(quote, str) or not normalize_ws(quote):
                return {"type": "build", "repo": repo}
            q_norm = normalize_ws(quote)
            texts = self.build_texts.get(repo, [])
            if any(q_norm in src for src in texts):
                return {"type": "build", "repo": repo, "quote": quote.strip()}
            snapped = _best_line_match(quote, self.build_raw_lines.get(repo, []), min_ratio=0.55)
            if snapped:
                return {"type": "build", "repo": repo, "quote": snapped[:200]}
            return {"type": "build", "repo": repo}

        if kind == "answer":
            turn = item.get("turn")
            if not isinstance(turn, int) or isinstance(turn, bool) or turn not in self.answers:
                return None
            raw_ans = self.answers[turn]
            norm_ans = normalize_ws(raw_ans)
            if not norm_ans:
                return None
            quote = item.get("quote")
            if isinstance(quote, str) and normalize_ws(quote) and normalize_ws(quote) in norm_ans:
                return {"type": "answer", "turn": turn, "quote": quote.strip()}
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw_ans) if s.strip()]
            if isinstance(quote, str) and quote.strip():
                snapped = _best_line_match(quote, sentences, min_ratio=0.45)
                if snapped and snapped in norm_ans:
                    return {"type": "answer", "turn": turn, "quote": snapped}
            fallback = _first_words(raw_ans, count=12)
            return {"type": "answer", "turn": turn, "quote": fallback} if fallback else None

        if kind == "resume":
            quote = item.get("quote")
            if not isinstance(quote, str) or not normalize_ws(quote):
                return None
            if normalize_ws(quote) in self.norm_resume_text:
                return {"type": "resume", "quote": quote.strip()}
            snapped = _best_line_match(quote, self.resume_lines, min_ratio=0.45)
            if snapped and snapped in self.norm_resume_text:
                return {"type": "resume", "quote": snapped}
            return None

        if kind == "job_description":
            quote = item.get("quote")
            if not isinstance(quote, str) or not normalize_ws(quote):
                return None
            if normalize_ws(quote) in self.norm_jd_text:
                return {"type": "job_description", "quote": quote.strip()}
            snapped = _best_line_match(quote, self.jd_lines, min_ratio=0.45)
            if snapped and snapped in self.norm_jd_text:
                return {"type": "job_description", "quote": snapped}
            return None

        return None

    def validate_list(self, items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate/snap an iterable of evidence items and deduplicate deterministically."""
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for raw in items:
            cleaned = self.validate_or_snap(raw)
            if cleaned is None:
                continue
            key = json.dumps(cleaned, sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(cleaned)
        return out

    def ensure_paired(
        self,
        items: Iterable[dict[str, Any]],
        *,
        repo_fallbacks: Iterable[dict[str, Any]] = (),
        answer_fallbacks: Iterable[dict[str, Any]] = (),
        require_conversation: bool = False,
    ) -> list[dict[str, Any]]:
        """Enforce harness paired-evidence rule (repo evidence + conversation evidence)."""
        validated = self.validate_list(items)
        has_repo = any(ev["type"] in REPOSITORY_EVIDENCE for ev in validated)
        has_ans = any(ev["type"] == "answer" for ev in validated)

        if not has_repo:
            for cand in self.validate_list(repo_fallbacks):
                if cand["type"] in REPOSITORY_EVIDENCE:
                    validated.append(cand)
                    has_repo = True
                    break

        if require_conversation and not has_ans:
            for cand in self.validate_list(answer_fallbacks):
                if cand["type"] == "answer":
                    validated.append(cand)
                    has_ans = True
                    break

        return self.validate_list(validated)
