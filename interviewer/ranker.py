"""Stateless deterministic candidate ranker with optional 1-call LLM reason polishing."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .analyzer import bullet_text, read_text
from .llm import LocalLLM
from .security import to_single_line

_VERDICT_TIERS = {"Author": 2, "Inconclusive": 1, "Not Author": 0}
_SKILL_WEIGHTS = {"ownership": 1.5, "understanding": 1.2, "design_reasoning": 1.2}


def _parse_jd_weights(job_text: str) -> dict[str, float]:
    """Parse must-have vs nice-to-have requirement weights from job_description.md."""
    weights: dict[str, float] = {}
    current_weight = 1.0
    in_requirements = False
    has_req_heading = False

    for line in job_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip().lower()
            if heading.startswith("requirements"):
                in_requirements = True
                has_req_heading = True
                current_weight = 1.5
            elif in_requirements:
                in_requirements = False
            continue
        if has_req_heading and not in_requirements:
            continue
        low = stripped.lower()
        if low.startswith("must have") or low.startswith("must-have") or low.startswith("required"):
            current_weight = 2.0
            continue
        if low.startswith("nice to have") or low.startswith("nice-to-have") or low.startswith("preferred") or low.startswith("good to have"):
            current_weight = 1.0
            continue
        bt = bullet_text(stripped)
        if bt:
            weights[bt.lower()] = current_weight
    return weights


def _req_weight(requirement: str, jd_weights: dict[str, float]) -> float:
    low = (requirement or "").strip().lower()
    if low in jd_weights:
        return jd_weights[low]
    req_tokens = set(re.findall(r"[a-z0-9_]{3,}", low))
    best_w = 1.0
    best_overlap = 0
    for jd_req, w in jd_weights.items():
        jd_tokens = set(re.findall(r"[a-z0-9_]{3,}", jd_req))
        overlap = len(req_tokens & jd_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_w = w
    return best_w if best_overlap >= 2 else 1.0


def _score_candidate(entry: dict[str, Any], jd_weights: dict[str, float]) -> dict[str, Any]:
    cid = str(entry["candidate"])
    report = entry.get("report") or {}
    verdict = report.get("verdict", "Inconclusive")
    tier = _VERDICT_TIERS.get(verdict, 1)

    projects = report.get("projects") or []
    author_projs = sum(1 for p in projects if p.get("verdict") == "Author")
    not_author_projs = sum(1 for p in projects if p.get("verdict") == "Not Author")

    job_fit = report.get("job_fit") or []
    jf_weighted_sum = 0.0
    jf_assessed = 0
    jf_levels: list[int] = []
    for item in job_fit:
        lvl = item.get("level")
        ev = item.get("evidence") or []
        if isinstance(lvl, int) and not isinstance(lvl, bool) and 1 <= lvl <= 4 and ev:
            w = _req_weight(str(item.get("requirement", "")), jd_weights)
            jf_weighted_sum += w * lvl
            jf_assessed += 1
            jf_levels.append(lvl)

    skills = report.get("skills") or {}
    skills_score = 0.0
    skill_summary: list[str] = []
    for area, w in _SKILL_WEIGHTS.items():
        s_obj = skills.get(area) or {}
        lvl = s_obj.get("level")
        ev = s_obj.get("evidence") or []
        if isinstance(lvl, int) and not isinstance(lvl, bool) and 1 <= lvl <= 4 and ev:
            skills_score += w * lvl
            skill_summary.append(f"{area}=L{lvl}")
        else:
            skill_summary.append(f"{area}=null")

    # Distinct evidence count (strictly repo/answer citations, ignoring fluency/resume length)
    ev_keys: set[str] = set()
    for ev in report.get("evidence") or []:
        if isinstance(ev, dict) and ev.get("type") in ("code", "commit", "build", "answer"):
            ev_keys.add(json.dumps(ev, sort_keys=True))
    for p in projects:
        for ev in p.get("evidence") or []:
            if isinstance(ev, dict) and ev.get("type") in ("code", "commit", "build", "answer"):
                ev_keys.add(json.dumps(ev, sort_keys=True))
    for area in _SKILL_WEIGHTS:
        for ev in (skills.get(area) or {}).get("evidence") or []:
            if isinstance(ev, dict) and ev.get("type") in ("code", "commit", "build", "answer"):
                ev_keys.add(json.dumps(ev, sort_keys=True))

    return {
        "candidate": cid,
        "verdict": verdict,
        "tier": tier,
        "author_projs": author_projs,
        "not_author_projs": not_author_projs,
        "total_projs": len(projects),
        "jf_score": round(jf_weighted_sum, 6),
        "jf_assessed": jf_assessed,
        "jf_total": len(job_fit),
        "jf_avg": round(sum(jf_levels) / len(jf_levels), 2) if jf_levels else 0.0,
        "skills_score": round(skills_score, 6),
        "skill_summary": ", ".join(skill_summary),
        "evidence_count": len(ev_keys),
    }


def rank_candidates(
    job_description: dict[str, str],
    reports: list[dict[str, Any]],
    llm: Optional[LocalLLM] = None,
) -> dict[str, Any]:
    """Rank candidates strictly on verified ownership, job_fit, skills, and evidence."""
    jd_text = read_text(job_description["path"])
    jd_weights = _parse_jd_weights(jd_text)

    scored = [_score_candidate(entry, jd_weights) for entry in reports]
    scored.sort(
        key=lambda s: (
            -s["tier"],
            -s["jf_score"],
            -s["skills_score"],
            -s["author_projs"],
            s["not_author_projs"],
            -s["evidence_count"],
            s["candidate"],
        )
    )

    lowest_author_jf = min((s["jf_score"] for s in scored if s["verdict"] == "Author"), default=None)

    reasons_by_cid: dict[str, str] = {}
    for s in scored:
        proj_part = f"{s['author_projs']}/{s['total_projs']} project(s) verified Author"
        jf_part = f"job_fit {s['jf_assessed']}/{s['jf_total']} assessed (weighted={s['jf_score']}, avg=L{s['jf_avg']})"
        base = f"Verdict={s['verdict']} ({proj_part}); {jf_part}; skills [{s['skill_summary']}]; {s['evidence_count']} evidence citation(s)."

        if s["verdict"] == "Inconclusive":
            if lowest_author_jf is not None and s["jf_score"] > lowest_author_jf:
                uncertainty = (
                    " Uncertainty matters here: higher partial job_fit than a verified Author above, "
                    "but held below Author tier until ownership is verified (ranked above Not Author)."
                )
            else:
                uncertainty = (
                    " Placed in Inconclusive tier strictly above Not Author and below verified Authors "
                    "because ownership evidence is incomplete or mixed."
                )
            base += uncertainty
        reasons_by_cid[s["candidate"]] = to_single_line(base)

    if llm is not None and scored:
        try:
            facts = [
                {
                    "rank": idx,
                    "candidate": s["candidate"],
                    "draft_reason": reasons_by_cid[s["candidate"]],
                }
                for idx, s in enumerate(scored, 1)
            ]
            polished = llm.generate_json(
                system_prompt=(
                    "Polish each candidate's single-line ranking reason into clear plain English while keeping "
                    "EVERY fact, verdict, level, and Inconclusive uncertainty note accurate. Do NOT change the order. "
                    "Return JSON: {\"reasons\": [{\"candidate\": \"...\", \"reason\": \"single-line reason\"}]}."
                ),
                user_prompt=json.dumps(facts),
                required_keys=("reasons",),
                max_tokens=500,
            )
            items = polished.get("reasons", [])
            if isinstance(items, list):
                by_cid = {
                    str(it.get("candidate")): to_single_line(str(it.get("reason", "")))
                    for it in items
                    if isinstance(it, dict) and to_single_line(str(it.get("reason", "")))
                }
                for cid in reasons_by_cid:
                    if cid in by_cid:
                        reasons_by_cid[cid] = by_cid[cid]
        except Exception:  # noqa: BLE001
            pass

    return {
        "ranking": [
            {
                "candidate": s["candidate"],
                "reason": reasons_by_cid[s["candidate"]],
            }
            for s in scored
        ]
    }
