# AGENTS.md

## Mission
Develop robotorchan-reliability as an independent, general-purpose reliability analysis and reliability-based design optimization package. Read all documents in docs/ before changing code. The development plan defines scope; numerical contracts take precedence over convenience. Report conflicts explicitly.

## Engineering rules
- Inspect current main, upstream robotorchan public APIs, dependency metadata and CI before implementation. Record commit SHAs and actual capabilities; do not infer compatibility from class names.
- Prefer PyTorch, BoTorch, GPyTorch and robotorchan public APIs for GP/BO/AL. Reuse existing UQ functionality when compatible. Classical reliability must work without a GP or optional robotorchan integration. Do not monkey-patch or depend on private upstream APIs.
- Use src layout, typed public interfaces, explicit random generators/seeds, documented tensor shapes, float64 numerical reference tests and CPU support. Never silently detach gradients, change device, clip probabilities or ignore unsupported constraints. Follow actual upstream supported versions; justify dependency additions and licenses.
- Keep mathematical algorithms separate from adapters, plotting, factory and orchestration. Avoid duplicate wrappers and speculative abstractions. Do not implement FastAPI here.
- Every numerical result must identify estimator, uncertainty type, assumptions, evaluation budget, convergence and failure status. Never report zero observed failures as proof of safety. Distinguish model uncertainty from sampling uncertainty.
- For each phase: inspect existing work, implement coherent functionality, add positive/negative and reference tests, run relevant checks, update docs and implementation-status, commit and open one PR where authorized. Do not stop at planning or inspection. If credentials or execution are unavailable, report exactly what was not done; never invent PRs or CI results.
- Run formatting/lint, targeted pytest, regression tests, package build and notebook execution as applicable. Use small deterministic CI tests and separate expensive statistical benchmarks. Fix formatting failures and continue within the phase when possible. Do not merge without authorization or rewrite shared history.
- Preserve backward compatibility, use clear error messages, document limitations, and never claim superiority without reproducible evidence. Report unsuccessful experiments too.
- User-facing progress reports in Japanese; code, public docstrings and identifiers in English. Include changed files, tests actually run, numerical results, remaining issues, commit/PR identifiers if available.
