# Google Colab T4 Run & Latency Report Guide

## 1. Upload / Clone to Colab
1. Open [notebooks/ai_interviewer.ipynb](../notebooks/ai_interviewer.ipynb) in Google Colab.
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Ensure both `interviewer/` (from this repo) and `src/` (starter kit containing `harness/` and `candidates/`) are available in `/content/` (e.g., via git clone of your repo into `/content/asysment`).

## 2. Run Setup & Offline Verification
- Run the setup cells top-to-bottom:
  - Installs pinned `llama-cpp-python==0.3.37` (`cu130` wheel), `diskcache==5.6.3`, `huggingface-hub==1.33.0`, and `pydantic==2.14.4`.
  - Downloads `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` (`qwen2.5-coder-7b-instruct-q4_k_m.gguf`) at pinned revision `13fb94bfda8c8cf22497dc57b78f391a9acb426a`, verifies its SHA-256 (`509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c`), and locks `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- The final cell strictly executes:
  ```python
  from harness import run
  run(MyCopilot())
  ```

## 3. Recording Final Latency, RAM & VRAM Numbers for Your Submission
After running `notebooks/ai_interviewer.ipynb` on Colab T4 across the sample candidates, record the printed `[telemetry:report]` `peak_ram_mb` and `peak_vram_mb` values alongside `runs/.../latency.json` (`start_seconds`, `suggest`, `record`, `notes`, `report`, and `rank` durations) for your Latency Report deliverable.

## 4. Optional Bonus Sourcing Pipeline (Run Separately with Internet)
```bash
python3 -m interviewer.sourcing --jd src/ranking/job_description.md --max 5
```
Set `GITHUB_TOKEN` optionally for higher GitHub REST API rate limits.
