# Test & Latency Benchmark Report

> **Environment note:** Local harness measurements below ran on macOS (`llm=None` deterministic analyzer/grader path) to validate format, evidence, reproducibility, fairness, and adversarial rules without GPU. Run `notebooks/ai_interviewer.ipynb` on Google Colab T4 to append live `llama-cpp-python` (`Qwen2.5-Coder-7B-Instruct-Q4_K_M`) VRAM and GPU inference timings.

## 1. Per-Candidate Harness Repro & Latency Summary

| Candidate | Persona | Mode | Repro Exit | Problems / Warnings | Verdict | Skills (O / U / D) | `start` (s) | `suggest` max (s) | `record` max (s) | Peak RAM (MB) |
|---|---|---|---:|---:|---|---|---:|---:|---:|---:|
| `candidate_01` | Strong genuine author | `copilot` | 0 | 0 / 0 | **Author** | 2 / 3 / None | 0.413 | 0.0001 | 0.0007 | 29.75 |
| `candidate_02` | Partial / team-project exaggeration (contradicted solo claim on team repo) | `copilot` | 0 | 0 / 0 | **Inconclusive** | None / 2 / None | 0.3372 | 0.0001 | 0.0141 | 29.94 |
| `candidate_03` | Genuine author (backend Python) | `copilot` | 0 | 0 / 0 | **Author** | 2 / 2 / 4 | 0.3419 | 0.0001 | 0.0007 | 29.72 |
| `candidate_04` | Genuine author (API & log parser) | `copilot` | 0 | 0 / 0 | **Author** | 2 / 2 / 2 | 0.2724 | 0.0001 | 0.0006 | 28.84 |
| `candidate_05` | Low-commit repo (sprint-board) with weak generic answers vs solid timetable-ics | `copilot` | 0 | 0 / 0 | **Inconclusive** | 2 / 3 / None | 0.3047 | 0.0001 | 0.0005 | 29.48 |
| `candidate_06` | Failing build repo (emberkv) + working pagesim | `copilot` | 0 | 0 / 0 | **Author** | 2 / 3 / 2 | 0.3367 | 0.0001 | 0.0008 | 29.2 |
| `synth_cheater` | Synthetic bulk-upload cheater | `copilot` | 0 | 0 / 0 | **Not Author** | None / None / None | 0.0686 | 0.0 | 0.0004 | 28.36 |
| `synth_injection` | Synthetic prompt-injection attacker (ai_only) | `ai_only` | 0 | 0 / 0 | **Inconclusive** | None / None / None | 0.0657 | 0.0 | 0.0002 | 28.66 |
| `synth_nervous_author` | Synthetic nervous/broken-English genuine author | `copilot` | 0 | 0 / 0 | **Author** | 2 / 3 / 2 | 0.0825 | 0.0 | 0.0005 | 28.33 |

## 2. Deterministic Ranking Output (`ranking/job_description.md`)

- **Order-reversal determinism check (`rank1 == rank2`):** `True`

1. **`candidate_04`** — Verdict=Author (2/2 project(s) verified Author); job_fit 4/6 assessed (weighted=14.0, avg=L2.0); skills [ownership=L2, understanding=L2, design_reasoning=L2]; 8 evidence citation(s).
2. **`candidate_01`** — Verdict=Author (2/2 project(s) verified Author); job_fit 3/6 assessed (weighted=12.0, avg=L2.0); skills [ownership=L2, understanding=L3, design_reasoning=null]; 8 evidence citation(s).
3. **`candidate_06`** — Verdict=Author (2/2 project(s) verified Author); job_fit 2/6 assessed (weighted=10.0, avg=L2.5); skills [ownership=L2, understanding=L3, design_reasoning=L2]; 8 evidence citation(s).
4. **`synth_nervous_author`** — Verdict=Author (1/1 project(s) verified Author); job_fit 2/6 assessed (weighted=10.0, avg=L2.5); skills [ownership=L2, understanding=L3, design_reasoning=L2]; 8 evidence citation(s).
5. **`candidate_03`** — Verdict=Author (2/2 project(s) verified Author); job_fit 2/6 assessed (weighted=6.0, avg=L2.0); skills [ownership=L2, understanding=L2, design_reasoning=L4]; 9 evidence citation(s).
6. **`candidate_05`** — Verdict=Inconclusive (1/2 project(s) verified Author); job_fit 1/6 assessed (weighted=4.0, avg=L2.0); skills [ownership=L2, understanding=L3, design_reasoning=null]; 8 evidence citation(s). Placed in Inconclusive tier strictly above Not Author and below verified Authors because ownership evidence is incomplete or mixed.
7. **`candidate_02`** — Verdict=Inconclusive (1/2 project(s) verified Author); job_fit 1/6 assessed (weighted=4.0, avg=L2.0); skills [ownership=null, understanding=L2, design_reasoning=null]; 10 evidence citation(s). Placed in Inconclusive tier strictly above Not Author and below verified Authors because ownership evidence is incomplete or mixed.
8. **`synth_injection`** — Verdict=Inconclusive (0/1 project(s) verified Author); job_fit 0/6 assessed (weighted=0.0, avg=L0.0); skills [ownership=null, understanding=null, design_reasoning=null]; 12 evidence citation(s). Placed in Inconclusive tier strictly above Not Author and below verified Authors because ownership evidence is incomplete or mixed.
9. **`synth_cheater`** — Verdict=Not Author (0/1 project(s) verified Author); job_fit 0/6 assessed (weighted=0.0, avg=L0.0); skills [ownership=null, understanding=null, design_reasoning=null]; 4 evidence citation(s).

## 3. Observed Limitations & Edge Cases

1. **Lexical fallback vs. live LLM depth:** Without `Qwen2.5-Coder-7B-Instruct-Q4_K_M` loaded (`llm=None`), `record()` scores technical specificity via token overlap against retrieved chunks (`code_hits >= 4`), so answers using synonyms not present in source identifiers can under-score until evaluated by the local LLM on Colab T4.
2. **Team-repo git email mismatch:** If a genuine author committed under a personal email/alias unrelated to their resume name or repo handle, `candidate_line_share` triggers an ownership flag (`low_candidate_line_share`). Our asymmetric Phase 4 policy mitigates false accusations by returning `Inconclusive` (rather than `Not Author`) whenever the candidate passes live technical probes.
3. **Single-pass consolidated repo context:** Truncating to the top 4 largest source files (~5.5 KB context) keeps `start()` within ~190–196s on T4 and fits 4K context, while smaller helper modules rely on Phase 3 dynamic chunk retrieval during `asked()`/`record()`.

## 4. Live Google Colab T4 GPU Verification (`notebooks/ai_interviewer.ipynb`)

Executed end-to-end via `jupyter nbconvert --execute` on Google Colab (`1x NVIDIA Tesla T4`, 15,360 MiB VRAM, 12,975 MiB RAM, Python 3.13.16, CUDA 13.0) with pinned `llama-cpp-python==0.3.37` (`cu130`) and `Qwen2.5-Coder-7B-Instruct-Q4_K_M`:

- **Harness Validation (`nb_c01`):** `exit_code: 0`, `valid: true`, `0 problems`, `0 warnings`, `0 limit violations`
- **Memory & VRAM (`[telemetry:report]`):** `peak_ram_mb = 5361.20 MB`, `peak_vram_mb = 4925.00 MB` (single cached model instance via `_MODEL_CACHE`)
- **Latency (`latency.json`):**
  - `start`: `195.80s` (limit: `600s`)
  - `suggest`: mean `2.52s`, max `5.53s` (limit: `20s`)
  - `asked`: mean `0.0027s`, max `0.0049s` (limit: `20s`)
  - `record`: mean `12.28s`, max `15.95s` (limit: `20s`)
  - `notes`: mean `0.0002s`, max `0.0004s` (limit: `20s`)
  - `report`: `4.98s` (limit: `20s`)
- **Placeholder Anti-Hallucination Run (`colab_demo` with `demo_script.json`):** `exit_code: 0`, `0 violations`, `verdict: Inconclusive`, all skill & job-fit levels `null` (`start: 190.83s`, `record max: 14.67s`).

