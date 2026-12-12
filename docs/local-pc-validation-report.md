# Local PC Validation Report

**Generated:** 2026-12-09  
**Target:** `D:\Aditya Sakarkar\Project\AI_2\New folder`  
**Dataset policy:** No Snapshot Serengeti files were downloaded, accessed, or extracted. Generated images were used only as software fixtures, never as research data; the six-image CLI sample is visibly marked artificial.

## Summary

| Stage | Status | Evidence |
|---|---|---|
| Environment | PASS with limits | Python 3.14.6; PyTorch 2.14.1+cpu; CPU execution works; CUDA unavailable |
| Dataset | PASS | Six artificial images inspected, reported, preprocessed and split 4/1/1 |
| CycleGAN | PASS on CPU | Forward, losses, one-batch training, checkpoint restore and generation covered by tests |
| Synthetic data | PASS for software behavior | Batch generation, provenance/metadata, validation and annotation-transfer cases covered by tests |
| YOLO | PASS on CPU | One-epoch YOLO11n fixture training, prediction/evaluation artifacts and measured smoke metrics covered by integration test |
| Experiments | PASS for requested smoke scope | Real-only one-epoch experiment executed; synthetic-ratio dataset construction and tracking covered by tests |
| Backend | PASS | API route matrix, file preview/annotation, upload cleanup, safe errors and job submission paths passed |
| Frontend | PASS | Seven routes, chart rendering, dataset filtering/details, live API, upload preview and 390px responsive navigation passed |
| Build and dependencies | PASS | Frontend production build passed; production npm audit found 0 vulnerabilities |

**Python test suite:** `python -m pytest -q` — exit code 0, **100 passed**.  
**Compilation:** `python -m compileall -q src scripts tests` — exit code 0.  
**Browser suite:** `cd frontend; npm run test:e2e` — exit code 0, **4 passed**.  
**Frontend build/audit:** `npm run build` — exit code 0; `npm audit --omit=dev` — 0 vulnerabilities.  
**Dataset CLI smoke:** fixture creation, `src.data.cli inspect`, `src.data.cli report`, and `scripts.prepare_dataset --images-only` — all exited 0; six inputs, zero rejected, zero corrupt, reproducible 4/1/1 splits.

## Environment and constraints

- Python available: CPython 3.14.6 (`C:\Python314\python.exe`). The project declares Python 3.11 as its target, but a Python 3.11 interpreter is not installed here; that exact runtime remains unverified.
- PyTorch: 2.14.1+cpu; CUDA build absent, `torch.cuda.is_available()` false, GPU count 0. CPU fallback is verified; CUDA execution is not.
- Dependencies used by the tests are installed, including Torch, torchvision, OpenCV, Pandas, FastAPI, Ultralytics, and pytest.
- Node.js 26.5.0 and Playwright Chromium are available.
- Docker is unavailable (Docker command missing). This project’s local API uses configured filesystem storage and needs no database/container for these tests; TestClient integration tests and a live local API were used instead.
- Live startup: `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`; `/api/health` returned HTTP 200 and `/openapi.json` returned HTTP 200. No dataset or model was loaded at startup.
- No real wildlife sample images were present or used.

## Failures and fixes

- **Final unresolved failures: none.**
- Initial browser assertions expected three demo night records and an empty-state view for a missing manifest. The test fixtures contain two night rows and the backend correctly reports a missing-manifest error. Updated the assertions to reflect observed behavior; no production defect was found.
- Initial API route-matrix test used a job ID with the wrong format and observed the documented invalid-ID response (400). The test was corrected to use a well-formed unknown ID when asserting not-found (404); no production defect was found.
- A PowerShell `Invoke-WebRequest` probe was blocked by noninteractive confirmation behavior; equivalent `curl.exe` probes succeeded.

## Coverage details

- **Dataset:** artificial fixture images only; image inspection, report generation, quality/corruption counts, preprocessing, split reproducibility, metadata/domain handling and annotation parsing are covered by CLI smoke and pytest tests.
- **CycleGAN:** CPU generator/discriminator forward passes, loss calculations, batch training, checkpoint save/restore and inference image generation are covered by the suite. No long-duration training was run.
- **Synthetic validation:** quality classification, provenance and metadata, source-to-output tracking and bounding-box transfer/review cases are covered by automated tests. No real learned model quality is claimed.
- **YOLO:** an automated one-epoch CPU training/evaluation run uses a tiny artificial annotated dataset. The emitted metric values are software-test outputs only and are not research results.
- **Experiments:** one real-only experiment smoke run produced its report/checkpoint artifacts in a temporary test directory. Ratio planning, synthetic sample eligibility/construction, provenance and experiment records are tested; a complete synthetic-trained experiment using generated wildlife images was not run.
- **API:** endpoint registration and representative success/error behaviors are exercised by TestClient tests. File upload validation/cleanup and safe missing-model errors are tested. The live browser session verified health/API connectivity, dataset error UI and local image preview. No actual model was available for successful model inference or generation; tests do not fabricate results.
- **Frontend:** all seven routes rendered in Chromium; chart rendering, dataset filtering/detail modal, live API status, image upload preview, missing-manifest error, and mobile navigation/no horizontal overflow at 390px were tested.

## Performance and issues

- No blocking performance issue was observed in the small local smoke tests.
- Vite emits a shared Recharts chunk of about 440 KB raw (118 KB gzip). This is not a test failure but may be worth monitoring for slower client networks.
- GPU performance, data-loader throughput at scale, and large-dataset storage behavior have not been benchmarked.

## Missing or unverified implementations

- Exact Python 3.11 compatibility has not been run on this PC.
- CUDA training/inference is unverified because the installed Torch is CPU-only and no GPU is exposed.
- No trained CycleGAN or YOLO checkpoint was available for end-to-end learned image generation or successful wildlife prediction.
- No real wildlife data was used; visual realism, species retention, annotation geometry on real samples, and research performance remain unvalidated.
- Full synthetic-ratio YOLO training, long training/resume after process interruption, Firefox/WebKit, and non-mobile device layouts were not run in this validation.
- No database-backed infrastructure is part of the tested local API configuration; Docker-dependent tests were not applicable.

## Local readiness checklist

- [x] No Snapshot Serengeti download, archive access, or extraction.
- [x] Small, visibly artificial fixture dataset created in the system temporary directory.
- [x] Python tests, CLI data preparation, API route checks and frontend E2E tests pass.
- [x] CPU fallback verified; no full-scale training started.
- [ ] Verify on the intended Python 3.11 environment.
- [ ] Verify CUDA on the target GPU environment.
- [ ] Run end-to-end inference/generation with locally supplied trained checkpoints and manually inspect real sample imagery before research use.

## Verdict

```yaml
environment:
  docker: UNAVAILABLE — docker command missing
  node: AVAILABLE — v26.5.0
  playwright: AVAILABLE — Chromium installed; browser suite passed
  infra-tier: FALLBACK(embedded/in-memory) — filesystem-backed local API; no database/container dependency
  browser-tier: PRIMARY(Playwright) — Chromium
startup: PASS — uvicorn local API; /api/health and /openapi.json returned HTTP 200
integration: PASS — exit_code: 0; passed: 100, failed: 0, skipped: 0; pytest unit and integration suite
e2e: PASS — exit_code: 0; passed: 4, failed: 0; routes, charts, dataset flow, upload preview, responsive navigation and live API
overall: NEEDS_SIGNOFF — CPU-local validation passed, but Python 3.11, CUDA, and successful inference/generation with trained models remain unverified
```
