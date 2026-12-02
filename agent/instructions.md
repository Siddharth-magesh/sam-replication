# SAM radius hypothesis

Prepare a controlled CIFAR-10 WideResNet-28-10 comparison of standard SAM and the full chain-rule derivative of the same normalized-gradient perturbation. The hypothesis is that independent radius calibration may reduce the corrected method's disadvantage. Results are not assumed. The detailed research plan is `D:\ML_Research\v1.tex`; the hardware guide is `D:\ML_Research\Hardware_access.pdf`.

Work on `codex/sam-radius-hypothesis`. Do not commit, push, launch remote machines, or start research training unless requested. Preserve existing `results/` and `experimental_results/`. Read the original model/trainer before changing numerical behavior. Keep the authors' model implementation and original requirements intact. New experiment code belongs in `experiments/sam_hypothesis/`, launch/setup utilities in `scripts/`, and the Colab smoke notebook in `notebooks/`.

Keep code concise, structured, and accurate. Comments should explain a mathematical or operational choice, not narrate obvious code. Add no unnecessary Markdown files, Python unit tests, test-case files, or GitHub CI workflows. Maintain only these two agent Markdown files; record short dated progress bullets in `tracker.md`.

## Numerical contract

Use Python 3.8.20, JAX 0.2.6, CUDA jaxlib 0.1.57+cuda110, Flax 0.2.2, TensorFlow 2.3.1, and NumPy 1.18.5. Setup creates a dedicated `.venv-sam` from an isolated legacy Python/CUDA toolchain. It changes only the runtime copy of requirements: absl-py 0.10.0 satisfies TensorFlow 2.3.1, and jaxlib selects the original CUDA wheel. Never silently upgrade the research stack. The official wheel index is https://storage.googleapis.com/jax-releases/jax_cuda_releases.html. CUDA 11.0/cuDNN 8.0.5 and ptxas 11.3 are taken from the previously successful replication environment. GPU execution still requires the Colab check; a successful install alone is insufficient.

Use the unchanged authors' WRN-28-10, Nesterov momentum 0.9, LR 0.1 with cosine decay, L2 0.0005 on all trainable parameters in both losses, and norm clipping at 5 after averaging. Eight local batches of 32 give batch 256. The new runner evaluates groups sequentially with `lax.scan` to bound activation memory; it retains separate first-pass BatchNorm states and averages them for evaluation. Both passes start from the same incoming state. The HVP is at original weights with its projected direction held constant. Zero base gradient means zero perturbation/correction; non-finite values fail visibly. No denominator stabilizer changes the normalized perturbation.

The fixed stratified split defaults to 45,000/5,000, split seed 2026. Normalization uses only the training subset. Reflection padding, crop and flip use saved epoch-seeded NumPy randomness; this is a reproducible adaptation of the original augmentation, not a bitwise reproduction of its stateful TensorFlow stream. Drop the training remainder, mask evaluation padding, and save indices and normalization. Pilot seed 0 evaluates both methods at radii 0.01, 0.05, 0.1. Selection uses final-epoch validation error, then validation loss, then smaller radius. Confirmation uses fresh paired seeds 1, 2, 3, with shared and selected radii deduplicated. Do not read official test examples during pilot/smoke. `freeze` locks selection before `confirm` can evaluate test data. Smoke results cannot unlock confirmation.

## Run on the prepared Linux GPU host

From `/workspace/sam-replication`, create a tmux session, then run:

```bash
python3 scripts/setup_legacy.py
bash scripts/run_hypothesis.sh all --output results/hypothesis-budget48
```

The `all` command already freezes and confirms automatically. For a manually staged pilot, use these commands within the same saved deadline:

```bash
bash scripts/run_hypothesis.sh freeze --output results/hypothesis-budget48
bash scripts/run_hypothesis.sh confirm --output results/hypothesis-budget48
```

The same command resumes an incomplete run and skips complete ones. Code, configuration, package, split, and runtime mismatches refuse reuse. Use a fresh output directory for changed protocols. SIGINT/SIGTERM request a checkpoint at the next training boundary; a killed process resumes from its last periodic checkpoint. tmux protects disconnects, not machine shutdown. Do not change files while a study is running. The main protocol targets A100 40 GB; the smoke notebook uses the full model and batch on a smaller training subset and does not promise compatibility with all GPUs.

## Outputs and interpretation

`protocol.json`, `source.zip`, `split.npz`, and `data.json` capture provenance. Every run has a console log, status, environment, initialization hash, atomic optimizer/BatchNorm/progress checkpoint, step JSONL/CSV, epoch JSON, diagnostics, and summary. Checkpoints contain no substituted or fabricated measurements. First-call compile-plus-execution time is separate from steady synchronized step time; evaluation/diagnostics/checkpoint costs are separate. Memory sampling is per-process NVIDIA-reported allocated memory at one-second intervals, not an exact peak live-tensor measurement; unavailable values are explicit.

Diagnostics use the same checkpoint and local batches for both raw directions, plus common-buffer post-clipping optimizer comparisons. They also record relative L2 agreement between HVP assembly and direct differentiation, and between the standard gradient and explicit stop-gradient differentiation, on the first real diagnostic sub-batch. Inspect these agreement values in Colab before research training; no toy or unit-test files are added. Radius sweeps report correction norms and ratios, cosines (null if undefined), perpendicular ratios, criterion/data loss increases, and Taylor residuals. Common-radius evaluation-mode projected ascent includes zero perturbation and is a lower-bound estimate. Reorthogonalized Lanczos gives approximate Ritz values, not certified eigenvalues. Train-eval and validation losses share preprocessing and mode. Confirmatory CSVs retain every seed; paired Student-t intervals are produced only for the complete prespecified seed set.

Reports contain CSV tables and PNG/PDF learning, radius, alignment, and sharpness plots. `results/hypothesis-report.zip` is automatically refreshed after each command with SHA-256 checksums; it excludes large `.msgpack` checkpoints. For a full downloadable backup use `bash scripts/run_hypothesis.sh bundle --output results/hypothesis --include-checkpoints`. Preserve full checkpoints on the remote disk until the report and any needed model backups have been retrieved. To refresh plots, run `bash scripts/run_hypothesis.sh report --output results/hypothesis`. No remote resource management is performed by these scripts.

## 50-hour allocation

Default study: two epochs per run, three radii (0.01, 0.05, 0.1), pilot seed 0 and paired confirmation seeds 1/2/3. Preserve all 45,000 training examples, full validation/test sets, batch 256 with eight groups of 32, float32 and the original gradient formulas. Cosine decay spans two epochs in every run. This is early-training evidence, not a converged reproduction. Worst case: 6 pilot plus 12 confirmation runs, approximately 35.2 training hours; allow 40-46 hours overall. Diagnostics retain the full radius sweep, ascent and Lanczos settings at epochs one and two.

The `all` phase finishes the pilot, freezes validation-only radius choices automatically, and confirms them. A persisted 48-hour elapsed-wall deadline begins at study creation, includes idle time, and never resets on resume. The supervisor requests a checkpoint at the deadline and kills the worker after a 120-second grace period if needed. A stopped study is incomplete, never a positive or negative hypothesis finding. No automatic machine shutdown is performed. Use a fresh output directory, and do not start a second directory to circumvent the allocation.

Augmentation is vectorized but must remain bitwise equivalent to the previous seeded crop/flip implementation. Diagnostic relative-L2 derivative discrepancies must be finite and <= 0.001 (a numerical check, not a hypothesis acceptance threshold). Existing smoke discrepancies range from 8.81e-6 to 3.64e-4; explicit stop-gradient agreement is exact.

## Diagnostic memory and repair restarts

Frozen-BatchNorm evaluation gradients and Hessian-vector products use sequential `lax.scan` over 32-example chunks, averaging all 256 diagnostic examples. Keep all ten Lanczos iterations and full reorthogonalization. Build diagnostic kernels once per worker; parameters, state, data and radius must remain dynamic arguments, not checkpoint-specific compiled constants. Release temporary optimizer/direction comparisons before geometric diagnostics. Training gradients remain unchanged.

For a code-repair restart, use a fresh output directory and `--deadline-from results/hypothesis-budget48` to inherit the original deadline. Preserve old evidence; never merge completed runs from different source snapshots. Full-run timings observed after the first budget launch were much faster than the four-step smoke estimate; do not use that smoke extrapolation as a validated runtime estimate.
