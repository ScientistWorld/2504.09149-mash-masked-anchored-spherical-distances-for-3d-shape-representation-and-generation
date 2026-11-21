> **Historical log.** The current gym has four conditions at 8,192/1,024 points and threshold 0.01. HARDENING.md distinguishes measured interim scores from the pending source-restoration verification.

# Progress

## What Works

- Paper analysis and method-agnostic problem/evaluation briefings are drafted.
- `method/mash.py` implements the core MASH fitting computation: anchor initialization, masked spherical harmonic patch distances, differentiable patch sampling, anchored inverse transformation, Chamfer fitting/coverage losses, and a boundary continuity term.
- Continuation audit found the implementation is not a surrogate: the paper's core MASH computational steps are present and identifiable.
- `data/procedural_shapes.py` creates deterministic sparse/noisy input point clouds with clean target surfaces for a scaled reconstruction benchmark.
- `baseline/input_points.py` writes a simple sparse-input reconstruction baseline in the same output format as the method.
- `eval/` computes method-agnostic point-cloud reconstruction metrics from saved artifacts only.
- Continuation audit verified that `eval/` does not import from `method/`, scores are not hardcoded, and workspace validation passes before scores exist.
- `python validate.py --compare` passes with import separation, artifact-based evaluation, and score/reference structure checks.
- Boundary-continuity loss was corrected to compare each anchor boundary only against other anchors' patch samples, matching the paper's `union_{j != i}` definition.
- Continuation audit on 2026-06-07 restored `core_claim` after reset: `method/mash.py` contains identifiable MASH computation rather than a surrogate, `eval/` is method-agnostic and artifact-based, and the official saved scores validate.

## Results

- Corrected-boundary GPU job `4261ed6c-345` completed successfully and restores `core_claim`.
- Sparse input baseline: `chamfer_l1=0.085420`, `chamfer_l2=0.006388`, `fscore=0.314259`, `hausdorff_max=0.203513`.
- Corrected MASH run: `chamfer_l1=0.054466`, `chamfer_l2=0.002521`, `fscore=0.704504`, `hausdorff_max=0.236403`.
- Compared with the previous MASH run, the boundary-continuity fix improved `chamfer_l1` from `0.057638` to `0.054466`, `fscore` from `0.675996` to `0.704504`, and `hausdorff_max` from `0.252437` to `0.236403`.
- CPU smoke job `052a81b3-b44` completed successfully on two procedural cases and wrote `scoring/scores.json`.
- Sparse input baseline: `chamfer_l1=0.131988`, `chamfer_l2=0.017621`, `fscore=0.252912`, `hausdorff_max=0.357855`.
- MASH core run: `chamfer_l1=0.146171`, `chamfer_l2=0.017420`, `fscore=0.156574`, `hausdorff_max=0.338484`.
- This reaches `method_runs` because the actual MASH optimization executes end-to-end. It is not `core_claim` yet because the MASH output does not clearly beat the baseline on the primary reconstruction metrics.
- GPU test job `42b56523-8f3` reached `core_claim` on three procedural cases. Sparse input baseline scored `chamfer_l1=0.085420`, `chamfer_l2=0.006388`, `fscore=0.314259`, `hausdorff_max=0.203513`; MASH scored `chamfer_l1=0.057638`, `chamfer_l2=0.002877`, `fscore=0.675996`, `hausdorff_max=0.252437`.
- Follow-up job `fa2b3cc4-6e6` used stricter final sample filtering and reproduced the same metrics, so the run did not improve the Hausdorff limitation.
- The audited and corrected MASH algorithm beats the sparse-input baseline on the main average reconstruction metrics and dense coverage metric across all packaged core cases.
- Sparse/noisy GPU job `cf488297-de8` completed successfully and promotes the reproduction to `core_claim_plus`.
- Sparse/noisy input baseline: `chamfer_l1=0.123179`, `chamfer_l2=0.011922`, `fscore=0.108612`, `hausdorff_max=0.295151`.
- Sparse/noisy MASH run: `chamfer_l1=0.084731`, `chamfer_l2=0.006077`, `fscore=0.450821`, `hausdorff_max=0.246912`.
- `scripts/reproduce.sh` now regenerates both the core procedural benchmark and the sparse/noisy benchmark, writing both experiments to `scoring/scores.json`.
- Final verification on 2026-06-07 found that MASH sampling still let clamped outside-cone rays influence the coverage loss. `method/mash.py` now filters rays by the current view cone as described in the paper.
- Verification rerun job `8a2532a7-91a` completed successfully with the corrected ray sampler. Core MASH scored `chamfer_l1=0.057206`, `chamfer_l2=0.002564`, `fscore=0.653011`, `hausdorff_max=0.210765`; sparse/noisy MASH scored `chamfer_l1=0.083384`, `chamfer_l2=0.005731`, `fscore=0.438019`, `hausdorff_max=0.258471`.

## Remaining

- Higher milestones would require implementing paper secondary generation experiments, moving from procedural shapes toward a real ShapeNet-style subset, or improving the core method enough to resolve the Hausdorff outlier limitation.
- A real ShapeNet-V2 reconstruction subset would make the benchmark closer to the paper's Table 1 but was not packaged in this core-claim reproduction.

## Issues

- The full ShapeNet-V2 reconstruction benchmark is not packaged for the first run. The current benchmark uses procedural 3D surfaces to validate the core reconstruction claim at small scale.
- Local smoke execution could not run because the login environment does not have `numpy` or `torch`; these are installed by `environment/setup.sh` for compute jobs.
- An attempted login-node standalone evaluation using the dependency-free fallback reader was stopped because the full point-cloud metric computation was consuming a CPU core. Full scoring should run inside submitted jobs or with NumPy available.
- The compact CPU smoke run exported only 652 and 742 MASH samples for targets with 1024 points, which hurt dense-target F-score and `chamfer_l1`. `method/mash.py` now supports a separate dense final sampling budget via `--sample-dirs`.
- `scoring/reference.json` now includes the scaled `procedural_reconstruction` gym entry so `scores.json` validates. The original paper-reported ShapeNet and Objaverse tables remain in the same file; the procedural entry is explicitly labeled as a local reproduction reference rather than a paper number.
- The core-claim run has a Hausdorff regression caused by a small number of distant final samples, especially on the sphere case. The next run raises the final sample confidence threshold while leaving the fitted MASH representation and training losses unchanged.
- The stricter final sample threshold did not change sample counts or metrics in job `fa2b3cc4-6e6`; a future fix likely needs a stronger geometric regularizer or output pruning based on the fitted representation, not just the current soft-gate threshold.
- The corrected MASH run still has worse `hausdorff_max` than the sparse-input baseline because a few final sampled patch points are distant outliers. This remains documented as a constraint metric and prevents claiming a higher milestone.
- The sparse/noisy setting improves `hausdorff_max` as well as average Chamfer and F-score, but it remains a procedural scaled substitute rather than the paper's full ShapeNet-V2 benchmark.
- Final verification rerun refreshed `scoring/scores.json` after the ray-filtering fix and `python validate.py --compare` passes.

## Historical deviations from the first reproduction

- Paper setting: ShapeNet-V2 surface reconstruction with 8,192 input points per object, 400 anchors, mask degree 3, and SH degree 2. Current reproduction setting: deterministic procedural surfaces with up to 384 sparse/noisy input points, reduced anchor count, mask degree 3, and SH degree 2. This scales data and anchor count down while preserving the MASH computation and optimization procedure.
- The `procedural_sparse_noisy_reconstruction` entry further reduces observations to 256 input points and raises noise to 0.03 to test the same reconstruction pipeline on a harder local setting.
- The implementation fixes SH degree at the paper's experimental value L=2 and uses centroid-radial normals for initialization on centered procedural shapes rather than full local normal estimation. The per-iteration ray filtering now follows the paper's masked sampling behavior by discarding sampled rays outside the current view cone.
- Paper also evaluates category-conditioned and image-conditioned generation. Those secondary applications are not implemented yet; the first target is the central representation/reconstruction claim.

## 2026-11-17: final hardening patch, verification pending

Read the paper, REDTEAM.md and REVIEW.md before batching changes. Restored
boundary fitting and denser loss samples; bbox-relative noise and paper sparse
density; fixed 50k FPS comparisons; added evaluator-derived normals and surface
thickness; global failure fill; all-attempt rank normalization; no method wall
clock cutoff; hidden-file isolation. Prepared one sequential job for fresh
reference/baselines, paired better/weaker variants and affected shortcuts.
See HARDENING.md for scope and pending checks. No new scores claimed yet.

## 2026-11-20: repair namespace discovery before repeating bundled verification

Job a4661016-865 generated version-5 train data and passed FPS, duplicate,
invalid-output, metric-parity and hidden-read probes. No fitting ran: Landlock
blocked workspace directory listing and Python could not discover namespace
packages. Both split boundaries now grant READ_DIR at the workspace root while
keeping hidden READ_FILE denied. Stdlib subprocess probes confirmed method and
baseline discovery and continued denial of evaluator, scoring and git contents.
The container probe now checks package discovery. Archived failed audit output,
restored the previous measured scores, and gated reference publication on
successful reference/baseline runs. No method, data or metric was changed from
the bundled submission. The same full verification job will be repeated.

## 2026-11-20: repair natural duplicate output and restore SH nonnegativity

Job a3eeec6e-b77 passed the sandbox probe and completed the first three
reference fits, but sparse MASH sampling exceeded the exact-duplicate output
constraint. Global failure fill and the publication guard worked; previous
reference scores remain intact. Export now preserves the distinct sampled
surface as a set, and SH distance nonnegativity uses the authors' ReLU instead
of the earlier softplus approximation. A small container algebra check covers
the initial plane, mask derivative, and collapsed-ray serialization. The
100-step fit is retained as a diagnostic because it was not consistently
weaker; five steps supplies an additional paired weak comparison. Archive:
notes/hardening/failed_a3eeec6e/. Full metrics, hybrid rejection and headroom
remain unverified. Resubmitting the bundled fresh reference/baseline/variant
and shortcut audit; no new scientific milestone claimed.

## 2026-11-21: resume after external worker loss

Job db427de1-1dd passed the FPS, boundary, invalid-output, metric-parity and
method-algebra checks. It completed the core train condition and three noisy
reference fits, then the scheduler reported worker-node death (exit -1).
There was no Python failure or reported divergence. Preserved 27 complete
source/input-matched final reference caches. The audit now resumes those
complete raw fits, writes future caches atomically, and refits any missing or
truncated case from the beginning. Metrics and baselines are recomputed.
Added a container cache-interruption check; method/data/evaluator settings are
unchanged. Validation passes. Scientific headroom and the hybrid comparison
remain pending; resubmitting the same bundled audit without a new milestone.

## 2026-11-21: complete audit, then restore remaining source settings

Job `65231d23-8d7` exited 0. All four train/test conditions, baselines and
affected shortcuts were scored. Invalid/empty/missing/duplicate/answer-access
attacks failed globally with complete worst-value rows. Jitter and offset
wrappers lost. The same-seed fit was bit-identical in fresh runs on one case
per condition. The 100-step checkpoint beats the reference +0.052125
(paired SE 0.003735); five steps loses -0.856141 (0.012288).

The noisy-only disk-splat hybrid still wins +0.194760 (0.006190), so the
review's principal issue remains open. Archived the complete successful
interim audit and published measured score files in
`notes/hardening/interim_65231d23/`. Checked the public source against the
current reproduction: it still differed in normalization, initial patch
scale, inverse-radius bounds, anchor sampling and optimizer settings.
Restored those together, retaining the paper's two-stage loss procedure.
Added small container algebra/frame checks; changed the now-redundant FPS
variant to input-only PCA denoising followed by the full MASH fit. Source
hashes document the restoration. Every main fit/baseline will run fresh;
source-bound caches cannot substitute old fits. One sequential job will
recheck science and affected shortcuts. No completed-hardening claim.

## 2026-11-21: resume source-restoration audit after worker drain

Job `a96dd356-f2f` passed correctness checks, completed the core train
condition and noisy reference/baselines, and saved nine denoised fits.
The scheduler reported SLURM worker drain; after the logs stopped advancing
the job was cancelled. There are 48 complete reference checkpoint sets and
nine denoised outputs matching the current code and inputs. Archived the
partial audit in `notes/hardening/interrupted_a96dd356/`. Added a resume
inventory and phase messages to the audit log; fitting, data, evaluation and
comparison settings are unchanged. Resubmitting the same bundled audit to
finish all conditions and hidden-test comparisons. Official scores and the
milestone remain unchanged; final scientific ordering is still unverified.
