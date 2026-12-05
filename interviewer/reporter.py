"""Deterministic final report aggregator with optional 1-call LLM summary synthesis."""

from __future__ import annotations

import re
from typing import Any, Optional

from .analyzer import CandidateAnalysis
from .engine import TurnRecord
from .evidence import EvidenceValidator, REPOSITORY_EVIDENCE
from .llm import LocalLLM
from .planner import InterviewPlanBundle

_GIT_OWNERSHIP_ANOMALIES = {
    "low_commit_count",
    "bulk_commit_spike",
    "timestamp_burst",
    "low_candidate_line_share",
}
_SKILL_AREAS = ("ownership", "understanding", "design_reasoning")


def _paired_evidence_from_turns(
    turns: list[TurnRecord],
    validator: EvidenceValidator,
    *,
    repo_fallbacks: list[dict[str, Any]] = (),
    answered: bool,
) -> list[dict[str, Any]]:
    raw_ev: list[dict[str, Any]] = []
    ans_fb: list[dict[str, Any]] = []
    repo_fb = list(repo_fallbacks)
    for t in turns:
        raw_ev.extend(t.evidence)
        for ev in t.evidence:
            if ev["type"] == "answer":
                ans_fb.append(ev)
            elif ev["type"] in REPOSITORY_EVIDENCE:
                repo_fb.append(ev)
    return validator.ensure_paired(
        raw_ev,
        repo_fallbacks=repo_fb,
        answer_fallbacks=ans_fb,
        require_conversation=answered,
    )


def _deterministic_summary(
    overall_verdict: str,
    project_results: list[dict[str, Any]],
    skills: dict[str, dict[str, Any]],
    turns: list[TurnRecord],
    analysis: CandidateAnalysis,
) -> str:
    non_empty = sum(1 for t in turns if not t.normalized.get("is_empty"))
    if non_empty == 0:
        return (
            "No non-empty candidate answers were recorded, so the overall verdict is Inconclusive and "
            "all null skill levels mean those areas were not assessed."
        )

    proj_desc = ", ".join(f"{p['name']} ({p['verdict']})" for p in project_results) or "none"
    skill_notes = []
    for area in _SKILL_AREAS:
        lvl = skills[area]["level"]
        if lvl is not None:
            skill_notes.append(f"{area}=L{lvl}")
        else:
            had_turn = any(t.area == area and not t.normalized.get("is_empty") for t in turns)
            reason = "contradicted or insufficient evidence" if had_turn else "not assessed"
            skill_notes.append(f"{area}=null ({reason})")

    flags = [
        f"{rname}:{','.join(ra.ownership_flags)}"
        for rname, ra in sorted(analysis.repo_analyses.items())
        if ra.ownership_flags
    ]
    flag_str = f" Forensic flags: {'; '.join(flags)}." if flags else ""
    return (
        f"Overall verdict: {overall_verdict} across {non_empty} answered turn(s). "
        f"Projects: {proj_desc}. Skills: {', '.join(skill_notes)}.{flag_str}"
    )


def build_final_report(
    analysis: CandidateAnalysis,
    plan_bundle: InterviewPlanBundle,
    turns: list[TurnRecord],
    validator: EvidenceValidator,
    llm: Optional[LocalLLM] = None,
) -> dict[str, Any]:
    """Aggregate turn judgments and git heuristics into the final harness-compliant report."""
    non_empty_turns = [t for t in turns if not t.normalized.get("is_empty")]
    answered = len(turns) > 0 and len(non_empty_turns) > 0

    all_repo_fallbacks: list[dict[str, Any]] = []
    for ra in analysis.repo_analyses.values():
        all_repo_fallbacks.extend(ra.default_evidence)

    # 1. Per-project asymmetric ownership verdicts
    projects_out: list[dict[str, Any]] = []
    for proj in plan_bundle.ordered_projects:
        pname = proj["name"]
        rname = proj.get("repo")
        ra = analysis.repo_analyses.get(rname) if rname else None
        if rname is None or ra is None:
            projects_out.append({"name": pname, "repo": None, "verdict": "Inconclusive", "evidence": []})
            continue

        proj_turns = [
            t for t in turns
            if not t.normalized.get("is_empty") and (t.project == pname or t.repo == rname)
        ]
        has_contradiction = any(t.verdict_signal == "contradicts_author" for t in proj_turns)
        supports = [t for t in proj_turns if t.verdict_signal == "supports_author" and t.level is not None]
        git_anomalies = [f for f in ra.ownership_flags if f in _GIT_OWNERSHIP_ANOMALIES]

        if not proj_turns:
            p_verdict = "Inconclusive"
        elif has_contradiction:
            p_verdict = "Not Author"
        elif git_anomalies:
            # Asymmetric rule: strong live answers + git anomaly -> Inconclusive (never falsely accuse);
            # severe git anomaly + weak/unclear live answers -> Not Author.
            p_verdict = "Inconclusive" if supports else "Not Author"
        elif supports:
            p_verdict = "Author"
        else:
            p_verdict = "Inconclusive"

        p_ev = _paired_evidence_from_turns(
            proj_turns,
            validator,
            repo_fallbacks=ra.default_evidence,
            answered=answered and p_verdict != "Inconclusive",
        )
        if p_verdict != "Inconclusive" and (
            not any(e["type"] in REPOSITORY_EVIDENCE for e in p_ev)
            or (answered and not any(e["type"] == "answer" for e in p_ev))
        ):
            p_verdict = "Inconclusive"

        projects_out.append(
            {
                "name": pname,
                "repo": rname,
                "verdict": p_verdict,
                "evidence": p_ev,
            }
        )

    # 2. Overall candidate verdict
    repo_proj_verdicts = [p["verdict"] for p in projects_out if p["repo"] is not None]
    if not answered or not repo_proj_verdicts:
        overall_verdict = "Inconclusive"
    elif all(v == "Author" for v in repo_proj_verdicts):
        overall_verdict = "Author"
    elif any(v == "Not Author" for v in repo_proj_verdicts) and not any(v == "Author" for v in repo_proj_verdicts):
        overall_verdict = "Not Author"
    else:
        overall_verdict = "Inconclusive"

    overall_ev = _paired_evidence_from_turns(
        non_empty_turns,
        validator,
        repo_fallbacks=all_repo_fallbacks,
        answered=answered and overall_verdict != "Inconclusive",
    )
    if overall_verdict != "Inconclusive" and (
        not any(e["type"] in REPOSITORY_EVIDENCE for e in overall_ev)
        or (answered and not any(e["type"] == "answer" for e in overall_ev))
    ):
        overall_verdict = "Inconclusive"

    # 3. Skill area levels (highest verified level backed by paired evidence; null if unassessed/contradicted)
    skills_out: dict[str, dict[str, Any]] = {}
    for area in _SKILL_AREAS:
        area_turns = [t for t in non_empty_turns if t.area == area]
        verified_turns = [t for t in area_turns if t.verdict_signal == "supports_author" and t.level in (1, 2, 3, 4)]
        contradicted = any(t.verdict_signal == "contradicts_author" for t in area_turns)

        if not verified_turns or (contradicted and len(verified_turns) <= 1):
            skills_out[area] = {"level": None, "evidence": []}
            continue

        top_level = max(int(t.level) for t in verified_turns if t.level is not None)
        s_ev = _paired_evidence_from_turns(
            verified_turns,
            validator,
            repo_fallbacks=all_repo_fallbacks,
            answered=answered,
        )
        if not any(e["type"] in REPOSITORY_EVIDENCE for e in s_ev) or (
            answered and not any(e["type"] == "answer" for e in s_ev)
        ):
            skills_out[area] = {"level": None, "evidence": []}
        else:
            skills_out[area] = {"level": top_level, "evidence": s_ev}

    # 4. Job Fit per concrete JD requirement
    job_fit_out: list[dict[str, Any]] = []
    for req in analysis.requirements:
        req_text = req["text"]
        req_tokens = set(re.findall(r"[a-z0-9_]{3,}", req_text.lower()))
        jd_ev = validator.validate_list([{"type": "job_description", "quote": req["quote"]}])

        matching_turns: list[TurnRecord] = []
        for t in non_empty_turns:
            if t.verdict_signal != "supports_author" or t.level not in (1, 2, 3, 4):
                continue
            if any(req_text.lower() in m.lower() or m.lower() in req_text.lower() for m in t.matched_jd_reqs):
                matching_turns.append(t)
                continue
            ans_tokens = set(re.findall(r"[a-z0-9_]{3,}", t.normalized.get("normalized_summary", "").lower()))
            if req_tokens and len(req_tokens & ans_tokens) >= 2:
                matching_turns.append(t)

        if not matching_turns:
            job_fit_out.append({"requirement": req_text, "level": None, "evidence": jd_ev})
            continue

        top_jf_level = max(int(t.level) for t in matching_turns if t.level is not None)
        jf_ev = _paired_evidence_from_turns(
            matching_turns,
            validator,
            repo_fallbacks=all_repo_fallbacks,
            answered=answered,
        )
        combined_ev = validator.validate_list(jd_ev + jf_ev)
        if not any(e["type"] in REPOSITORY_EVIDENCE for e in combined_ev) or (
            answered and not any(e["type"] == "answer" for e in combined_ev)
        ):
            job_fit_out.append({"requirement": req_text, "level": None, "evidence": jd_ev})
        else:
            job_fit_out.append({"requirement": req_text, "level": top_jf_level, "evidence": combined_ev})

    # 5. Heuristics
    heuristics_out: list[dict[str, Any]] = []
    for rname in sorted(analysis.repo_analyses):
        heuristics_out.extend(analysis.repo_analyses[rname].heuristics)

    # 6. Summary (deterministic baseline + optional 1-call LLM synthesis)
    summary = _deterministic_summary(overall_verdict, projects_out, skills_out, turns, analysis)
    if llm is not None and answered:
        try:
            synth = llm.generate_json(
                system_prompt=(
                    "Write a concise, objective 2-3 sentence interview summary strictly from the provided facts. "
                    "Do NOT change verdicts or invent numbers. Explicitly note any null areas (unassessed vs contradicted). "
                    "Return JSON: {\"summary\": \"...\"}."
                ),
                user_prompt=(
                    f"VERDICT: {overall_verdict}\n"
                    f"PROJECTS: {[(p['name'], p['verdict']) for p in projects_out]}\n"
                    f"SKILLS: { {k: v['level'] for k, v in skills_out.items()} }\n"
                    f"TURNS: {[(t.turn, t.area, t.project, t.verdict_signal, t.level) for t in non_empty_turns]}\n"
                    f"BASELINE: {summary}"
                ),
                required_keys=("summary",),
                max_tokens=180,
            )
            cand_summary = str(synth.get("summary", "")).strip()
            if cand_summary:
                summary = cand_summary
        except Exception:  # noqa: BLE001
            pass

    return {
        "verdict": overall_verdict,
        "evidence": overall_ev,
        "summary": summary,
        "projects": projects_out,
        "skills": skills_out,
        "job_fit": job_fit_out,
        "heuristics": heuristics_out,
    }
