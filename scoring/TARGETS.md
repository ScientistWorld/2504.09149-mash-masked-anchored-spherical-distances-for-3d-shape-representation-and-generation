# Evaluation Targets

Four scored experiments, all with the same metrics and failure rules:

| Experiment | Weight | Input points | Noise sigma / bbox diagonal |
|---|---:|---:|---:|
| procedural_reconstruction | 0.40 | 8192 | 0.002 |
| procedural_noisy_reconstruction | 0.20 | 8192 | 0.005 |
| procedural_sparse_reconstruction | 0.20 | 1024 | 0.002 |
| procedural_nonuniform_reconstruction | 0.20 | 8192 | 0.002 |

The last condition has an approximately 30x sampling-density gradient. Each
has 24 visible and 40 held-out shapes (80 held-out in the high-noise condition), with independent seeds and the same
measurement interface and difficulty.

| Metric | Better | Coefficient | Quantity |
|---|---|---:|---|
| chamfer_l1 | lower | 1 | mean two-way distance (primary) |
| chamfer_l2 | lower | 0.5 | mean two-way squared distance |
| fscore | higher | 1 | harmonic mean of precision and recall at 0.01 |
| precision | higher | 0.5 | surface fidelity |
| recall | higher | 0.25 | surface coverage |
| hausdorff | lower | 0.25 | worst miss or stray point |
| normal_consistency | higher | 0.5 | symmetric absolute normal dot product |
| normal_angle | lower | 0.25 | unoriented normal error, degrees |
| surface_thickness | lower | 1 | RMS displacement normal to clean surface |

Rank is the sum of experiment weight times absolute coefficient times
improvement in the metric's better direction over the fixed reference,
divided by its population standard deviation across **all** attempts being
ranked, including baselines and failures. A metric with zero variation
contributes zero. `scripts/rank.py` implements this rule and paired standard
errors. Only `experiments.*.results` in the two score files is ranked; no audit
rank or status is a substitute for those measurements.

Per-point distances are clipped at 0.2 (twenty tolerances), which bounds the
distance metrics and sets the failure values: 0.2 for `chamfer_l1` and
`hausdorff`, 0.04 for `chamfer_l2`.

Each run must return every case, exit successfully, contain finite (P,3)
arrays with 1..500000 rows and at most 1% exact repetition, and achieve mean
F-score at least as high as the evaluator's input-point comparison. Any
failure gives worst values in **all four** experiments, with no missing keys.

The published ShapeNet/Objaverse numbers remain under `_paper_reported` in
reference.json, outside the scored experiments. Generative performance,
watertight mesh extraction, parameter count and speed are not measured here.

Normal displacements are capped at 0.02 (twice the distance tolerance) before
RMS aggregation; failed runs receive 0.02 for `surface_thickness`. Larger
stray geometry is also measured by Chamfer and Hausdorff.
