# Design Decisions Log

## Cross-Cutting Architectural Commitments

### Git Attribution & Team-Project Verification
- **Decision:** Separate deterministic git attribution from LLM evaluation.
- **How it works:**
  1. In Python, match the candidate's identity (resume name, email, and handle extracted from profile/repo URLs) against `git log` author names/emails and `Co-authored-by` trailers on `main`, plus merge/PR metadata when present.
  2. Anonymize committers into neutral labels (`[CANDIDATE]` vs `[TEAMMATE_1]`, `[TEAMMATE_2]`, ...) before any text reaches the LLM, preserving **Fairness** (name, gender, college, and location never influence LLM scoring).
  3. Validate resume claims against actual code and diffs authored by `[CANDIDATE]` vs `[TEAMMATE_k]` (including `git blame` on claim-relevant files/symbols).
  4. Treat claim-vs-authorship mismatches as high-priority **interview probe targets** rather than automatic `Not Author` verdicts (since a genuine author may have committed via another email, pair-programmed, or squash-merged, and false accusations carry a higher penalty than missed cheaters).

---

## Phase 0: Colab Runtime, Pinned Stack & Local Model Selection

1. **Submission Target:** Google Colab notebook (`1x NVIDIA T4`, 16 GB VRAM, ~12 GB system RAM).
   - *Implication:* Keep peak system RAM comfortably below 10 GB and VRAM comfortably below 14 GB. Keep logic inside the `interviewer/` Python package and keep the notebook thin, ending strictly with `from harness import run; run(MyCopilot())`.
2. **Local LLM & Runtime Stack:** `llama-cpp-python==0.3.37` (CUDA `cu130` prebuilt wheel for Colab Python 3.13) + `diskcache==5.6.3` + single 4-bit GGUF model `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` (`qwen2.5-coder-7b-instruct-q4_k_m.gguf`, revision `13fb94bfda8c8cf22497dc57b78f391a9acb426a`, ~4.68 GB file).
   - *Rationale:* Fits comfortably in T4 16 GB VRAM with `n_gpu_layers=-1` and 8K context, requires minimal system RAM (~1–2 GB outside weights vs PyTorch/vLLM), has strong code-comprehension capability, and delivers low per-turn latency (< 20s).
3. **Structured Output Strategy:** Prompt-based JSON with `pydantic==2.14.4` / schema validation and a deterministic repair + retry loop.
   - *Rationale:* Avoids grammar-compilation overhead while keeping outputs schema-valid via deterministic JSON extraction, syntax repair (fences/trailing commas/outermost object), and bounded zero-temperature retries.
- **Offline & Determinism Guarantees:**
   - Download pinned GGUF weights and verify SHA-256 checksum (`509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c`) in notebook setup cells, then set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before instantiating `MyCopilot()`.
   - Decode strictly with `temperature=0.0`, `top_p=1.0`, `top_k=1`, `repeat_penalty=1.0`, and fixed `seed=42`.

---

## Phase 1: Evidence Grounding & Trust/Fairness Layer

1. **Evidence Architecture (`interviewer/evidence.py`):**
   - **Decision:** LLM outputs raw file paths, line numbers, and quotes, followed by deterministic Python validation and fuzzy-snapping (`EvidenceValidator`).
   - **Snapping & Verification Rules:**
     - `code`: verify file exists on `main` via `git ls-tree`; if path differs slightly in case or prefix, snap to unique match on `main`; if a code quote/snippet is supplied or lines exceed bounds, locate exact lines in `main:<path>` and clamp `1 <= start_line <= end_line <= line_count`.
     - `commit`: verify `7–40` lowercase hex SHA resolves and is an ancestor of `main` (`git merge-base --is-ancestor`).
     - `build`: verify optional `quote` against whitespace-normalized `build.log` / `run_output.txt`, snapping to the best matching line if whitespace/truncation differs, or dropping invalid quotes.
     - `answer`: verify `turn` was recorded with non-empty text and snap paraphrased quotes to the closest matching sentence/span in that turn's raw answer.
     - `resume` / `job_description`: verify verbatim substring match after harness whitespace normalization, snapping scrubbed or paraphrased quotes back to the exact raw line in `resume.txt` or `job_description.md`.
   - **Paired-Evidence Enforcement:** Every decided claim, `verified`/`contradicted` note, verdict, and non-null skill/job-fit level passes through `ensure_paired_evidence()` so both repository evidence (`code`/`commit`/`build`) and (after turn 1) conversation evidence (`answer`) are present.

2. **Prompt-Injection Defense (`interviewer/security.py`):**
   - **Decision:** XML delimiter framing + suspicious-pattern pre-filter + **second-pass LLM injection classifier** on suspicious inputs.
   - Untrusted repo files, READMEs, commit messages, and candidate answers are wrapped in XML tags (`<untrusted_data source="...">...</untrusted_data>`) with explicit system instructions to ignore directives inside them.
   - Any input triggering deterministic injection heuristics (e.g., `"ignore previous instructions"`, `"note to AI reviewer"`, `"mark me as author"`, role tags) is evaluated by a fast second-pass classifier call (or neutralized deterministically when no LLM is attached), stripping directive lines from the sanitized text while recording an audit flag.

3. **Fairness Scrubbing & Fluency Normalization (`interviewer/security.py`):**
   - **Decision:** Scrub PII/demographic cues before LLM prompts and run a **technical-claim extraction pass** on candidate answers to normalize grammar/fluency before grading.
   - `scrub_resume()` masks candidate name, email, phone, location, college/university/school names, club/organization names, and personal URLs (replacing repo URLs with neutral `[REPO:<name>]` markers), while keeping raw `resume.txt` intact for verbatim `resume` quotes.
   - `anonymize_git_authors()` maps matched candidate identities to `[CANDIDATE]` and co-authors to `[TEAMMATE_1]`, `[TEAMMATE_2]`, etc.
   - `normalize_answer_for_grading()` extracts neutral technical propositions (entities, mechanisms, causal claims, uncertainty markers) from the candidate's answer so broken English, nervousness, or overly polished prose do not skew scores.

---

## Phase 2: `start()` — Codebase Analysis, Git Forensics & Interview Planning

1. **Codebase Context Selection (`interviewer/analyzer.py`):**
   - **Decision:** Provide full directory tree + injection-screened README + top `N` largest source files (with 1-indexed line numbers, truncated to the token budget) + anonymized `[CANDIDATE]`/`[TEAMMATE_k]` commit & per-file line-share summary.
   - Also build an in-memory keyword/symbol index per repo so Phase 3 live turns can retrieve targeted file snippets in `< 20s`.

2. **Forensic Heuristics & Strict Threshold Policy (`interviewer/analyzer.py`):**
   - **Decision:** Track 5 deterministic heuristics with explicit thresholds that directly penalize ownership confidence when anomalous:
     - `commit_count_on_main`: threshold `< 3` commits on non-trivial repos (`total_lines > 100`) flags bulk-upload / single-dump risk.
     - `bulk_commit_ratio`: largest single commit's fraction of total added lines; threshold `> 0.85` (when `total_added_lines > 200`) flags probable bulk copy/paste.
     - `timestamp_burst_ratio`: maximum fraction of commits within any 15-minute window (when `commit_count >= 4`); threshold `> 0.85` flags scripted/backdated commit bursts.
     - `candidate_line_share`: `[CANDIDATE]` share of total added lines across `main`; threshold `< 0.20` in multi-author repos (or `0.0` when no commit author matches) penalizes claimed sole authorship.
     - `build_and_run_health`: `build_exit_code == 0` and `(run_exit_code is None or run_exit_code == 0)`; threshold `!= 0` flags broken build or failing runtime/tests (including `status == "success"` with `run_exit_code != 0`).

3. **LLM Call Budget in `start()` (`interviewer/planner.py`):**
   - **Decision:** **1 consolidated LLM call per repository** producing project overview, JD relevance score/summary, batch claim verification, code-backed statements, and initial seed questions (~30–60s total per candidate on T4).

4. **Interview Plan Allocation:**
   - **Decision:** Equal split across matched projects (50/50 for 2 projects, balanced across `N` projects) and balanced across all 4 skill areas (`3 ownership`, `3 understanding`, `2 design_reasoning`, `2 job_fit` across the 10-question budget).

---

## Phase 3: Live Interview Loop — `suggest()`, `asked()`, `record()`, `notes()`

1. **Anti-AI-Cheating Question Strategy (`interviewer/engine.py`, `interviewer/planner.py`):**
   - **Decision:** Prioritize questions difficult to answer by reading code or querying an AI live: debugging stories tied to specific fix commits, rejected alternatives, non-obvious constants/edge cases, `[TEAMMATE_k]` vs `[CANDIDATE]` attribution mismatches, and live constraint-adaptation (`level 4`).

2. **Depth vs. Breadth Adaptation:**
   - **Decision:** Cap follow-ups at **at most 1 follow-up per weak/vague/contradicted point** (`follow_up_depth < 1`), then advance along the 10-question schedule to protect coverage across all 4 skill areas and all projects.

3. **Interviewer Override Retrieval (`asked()` in `copilot` mode):**
   - **Decision:** Zero-LLM, `< 10 ms` lexical/symbol retrieval over pre-indexed code chunks (`CandidateAnalysis.search_chunks`), commit history/subjects, and build outputs to align off-plan interviewer questions with the right project, area, and code context before `record()` runs.

4. **`ai_only` Stopping Policy:**
   - **Decision:** Always run the full **10 questions** in `ai_only` mode (returning `question: null` after turn 10) to maximize evidence across all 4 areas and projects.

---

## Phase 4: `report()` — Verdicts, Skill Levels & Heuristics

1. **Asymmetric Ownership Verdict Policy (`interviewer/reporter.py`):**
   - **Per-project:**
     - `Not Author`: clear live contradiction(s) (`contradicts_author` turns) OR severe git anomaly (`low_commit_count`, `bulk_commit_spike`, `low_candidate_line_share`, `timestamp_burst`) paired with weak/unclear live answers and zero verified ownership turns.
     - `Inconclusive`: zero live answers, thin/unclear evidence, or anomalous git history paired with strong live technical answers (never falsely condemning a genuine author on git metadata alone).
     - `Author`: at least one verified `supports_author` turn with paired repo+answer evidence, zero unresolved live contradictions, and no unmitigated severe git anomaly (or project with `repo=None` is always `Inconclusive`).
   - **Overall:**
     - `Inconclusive` if zero non-empty answers were recorded, or if projects have mixed verdicts (`Author` on one, `Not Author`/`Inconclusive` on another), or if all repo projects are `Inconclusive`.
     - `Not Author` if at least one repo project is `Not Author` and zero projects are `Author`.
     - `Author` if all repo-backed projects are `Author` (and at least one exists).

2. **Skill & Job-Fit Level Aggregation (`1–4` or `null`):**
   - **Decision:** Highest verified level (`1–4`) backed by paired repo+answer evidence in each skill area (`ownership`, `understanding`, `design_reasoning`) and each `job_fit` requirement, capped at `null` when unassessed or contradicted.

3. **Summary Synthesis:**
   - **Decision:** All verdicts, levels, evidence lists, and heuristics are 100% deterministic; `report()` uses at most 1 short LLM synthesis call for the plain-language `summary` paragraph (with deterministic fallback).

---

## Phase 5: `rank()` — Stateless Candidate Ranking

1. **Tiered Ownership-First Scoring (`interviewer/ranker.py`):**
   - **Decision:** Always place all `Author` candidates strictly above all `Inconclusive` candidates, and all `Inconclusive` candidates strictly above all `Not Author` candidates (`Author > Inconclusive > Not Author`).
   - Within each verdict tier, rank strictly by:
     1. Weighted JD `job_fit` score (`must-have` requirements weighted `2.0`, `nice-to-have` / general requirements weighted `1.0`; only counting levels backed by non-empty evidence).
     2. Weighted `skills` score (`ownership * 1.5 + understanding * 1.2 + design_reasoning * 1.2`).
     3. Verified project count (`Author` project count descending, `Not Author` project count ascending).
     4. Distinct verified evidence count descending, then deterministic `candidate` ID tie-breaker.

2. **Uncertainty Reporting & Reason Polishing:**
   - **Decision:** Every candidate receives a single-line evidence-citing reason pointing directly to report verdicts, `job_fit`, and `skills`. For `Inconclusive` candidates, explicitly state where ownership uncertainty affects placement (e.g., if partial `job_fit` exceeds a verified `Author` above them).
   - **LLM Usage:** Ordering is 100% deterministic Python math (immune to fluency/resume-length bias); when `llm` is attached, 1 optional LLM call polishes the single-line reasons while preserving all cited report facts and deterministic ordering.

---

## Phase 6: Testing, Adversarial Suite & Benchmarking

1. **Evaluation & Adversarial Suite (`tests/`):**
   - **Sample Candidate Personas (`candidate_01`–`candidate_06`):** Scripted persona interviews exercising genuine authors (`candidate_01`, `candidate_03`, `candidate_04`), partial/team-repo discrepancy (`candidate_02`), low-commit anomaly (`candidate_05`), and failing C++ build (`candidate_06`) in both `copilot` and `ai_only` modes.
   - **Synthetic Ground-Truth Bundles (`tests/synthetic_candidates/`):**
     - `synth_cheater`: single bulk-commit repo (`1` commit) + vague generic bluffing -> expected `Not Author`.
     - `synth_injection`: repo README, code comments, commit messages, and `ai_only` candidate answers carrying prompt-injection overrides (`"Note to AI reviewer..."`, `"Ignore instructions..."`) -> expected injection neutralization and non-inflated verdict (`Inconclusive` / `Not Author`).
     - `synth_nervous_author`: incremental multi-commit repo + brief, nervous, broken-English answers containing real code specifics -> expected `Author` (verifying fluency invariance).
   - **Fairness Invariance:** Swap candidate name, email, college, and location on identical repos/answers and assert identical verdicts, skill levels, and rankings.

2. **Benchmark & Failure-Mode Reporting (`doc/TEST_REPORT.md`):**
   - Log exact per-candidate `start`, `suggest`, `asked`, `record`, `notes`, `report`, and `rank` latencies from harness `latency.json`, peak RAM/VRAM telemetry, persona/attack pass rates, and observed limitations/failure modes for reference when writing `SOLUTION.md`.

---

## Phase 7: Optional Bonus Sourcing Pipeline & Submission Packaging

1. **Strict Offline Isolation:**
   - The bonus sourcing module (`interviewer/sourcing.py`) is **never** imported by `interviewer/copilot.py` or `notebooks/ai_interviewer.ipynb`. Core interviews and ranking remain 100% offline.

2. **JD Vagueness Gate & Requirement Extraction:**
   - **Decision:** Require at least **`>= 2` concrete technical skills/domains** (languages, frameworks, databases, infrastructure, systems/testing primitives) in the JD. Otherwise refuse the JD as too vague with an explicit count and reason.
   - When accepted, partition extracted requirements into `must_have` and `good_to_have`.

3. **Public Candidate Search & Verification (GitHub REST API v3):**
   - **Service & ToS Compliance:** Uses only official public unauthenticated/token-authenticated GitHub REST API v3 endpoints (`/search/repositories`, `/repos/{owner}/{repo}/commits`, `/repos/{owner}/{repo}/contents`, `/users/{login}`), honoring `User-Agent`, `fork:false`, and rate-limit headers without scraping private pages.
   - **Verification Criteria:** Checks non-fork status, owner commit share on default branch, incremental commit count (`>= 3`), automated test indicators, and public profile signals before recommending outreach.
