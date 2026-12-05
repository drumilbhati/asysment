"""Harness-facing Copilot class integrating Phases 0-3 (Phases 4-5 added next)."""

from __future__ import annotations

import os
import sys
from typing import Any, Optional

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from interviewer.analyzer import CandidateAnalysis, analyze_candidate, read_text
from interviewer.engine import InterviewEngine
from interviewer.evidence import EvidenceValidator
from interviewer.llm import DEFAULT_SEED, LocalLLM, log_memory_stats, set_global_determinism
from interviewer.planner import InterviewPlanBundle, build_interview_plan
from interviewer.ranker import rank_candidates
from interviewer.reporter import build_final_report


class MyCopilot:
    """AI Interviewer harness adapter."""

    def __init__(self, llm: Optional[LocalLLM] = None) -> None:
        set_global_determinism(DEFAULT_SEED)
        if llm is not None:
            self.llm: Optional[LocalLLM] = llm
        elif os.environ.get("INTERVIEWER_MODEL_PATH") and os.path.isfile(os.environ["INTERVIEWER_MODEL_PATH"]):
            self.llm = LocalLLM()
        else:
            self.llm = None

        self.mode: str = "copilot"
        self.validator: Optional[EvidenceValidator] = None
        self.analysis: Optional[CandidateAnalysis] = None
        self.plan_bundle: Optional[InterviewPlanBundle] = None
        self.engine: Optional[InterviewEngine] = None

    def start(
        self,
        resume: dict[str, str],
        repos: list[dict[str, str]],
        job_description: dict[str, str],
        build_results: list[dict[str, Any]],
        mode: str,
    ) -> dict[str, Any]:
        self.mode = mode
        resume_text = read_text(resume["text_path"])
        jd_text = read_text(job_description["path"])
        repo_paths = {r["name"]: r["path"] for r in repos}
        builds_map = {b["repo"]: b for b in build_results}

        self.validator = EvidenceValidator(
            repos=repo_paths,
            resume_text=resume_text,
            job_description_text=jd_text,
            build_results=builds_map,
        )
        self.analysis = analyze_candidate(
            resume_text=resume_text,
            repos=repos,
            job_description_text=jd_text,
            build_results=build_results,
            validator=self.validator,
            llm=self.llm,
        )
        self.plan_bundle = build_interview_plan(self.analysis, self.validator, llm=self.llm)
        self.engine = InterviewEngine(
            mode=mode,
            analysis=self.analysis,
            plan_bundle=self.plan_bundle,
            validator=self.validator,
            llm=self.llm,
        )
        return self.plan_bundle.brief

    def suggest(self) -> dict[str, Any]:
        assert self.engine is not None, "start() must be called before suggest()"
        return self.engine.suggest()

    def asked(self, question: str) -> dict[str, Any]:
        assert self.engine is not None, "start() must be called before asked()"
        return self.engine.asked(question)

    def record(self, candidate_answer: str) -> dict[str, Any]:
        assert self.engine is not None, "start() must be called before record()"
        return self.engine.record(candidate_answer)

    def notes(self) -> dict[str, Any]:
        assert self.engine is not None, "start() must be called before notes()"
        return self.engine.notes()

    def report(self) -> dict[str, Any]:
        assert self.analysis is not None and self.plan_bundle is not None and self.validator is not None
        turns = self.engine.turns if self.engine is not None else []
        result = build_final_report(
            analysis=self.analysis,
            plan_bundle=self.plan_bundle,
            turns=turns,
            validator=self.validator,
            llm=self.llm,
        )
        log_memory_stats("report")
        return result

    def rank(self, job_description: dict[str, str], reports: list[dict[str, Any]]) -> dict[str, Any]:
        return rank_candidates(job_description, reports, llm=self.llm)
