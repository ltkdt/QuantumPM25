# Validation of the delivered code

These checks validate SOFTWARE, not the paper's performance claims.
The complete 400-epoch research sweep has NOT been run in this workspace.

## Passed

- 11 unit tests: dense independent circuit reference; norm/gradient checks;
  RZ-only invariance; final RZ invisibility; No-CNOT rotation collapse;
  parameter counts L1–10; validation/test-reference isolation; causal sensor
  windows; BH/DM/block CI; common-depth validation-only selection;
  multiplicity families and seed-averaged loss; macro seed SD.
- End-to-end real-data smoke: 4 sensors, all 5 variants at L1, one seed,
  2 epochs, all 13 baseline jobs per sensor: 72 complete jobs.
- Full combinatorial smoke on generated synthetic data (140 observations):
  5 seeds x 4 sensors x 5 variants x 10 depths = 1,000 VQC jobs at 1 epoch,
  plus 60 MLP/Hybrid-causal20/BR jobs. Asserted every sensor/seed/variant
  contains all ten depths; 148,400 individual prediction rows archived.
- Reporting generated 10 figure types, each PNG/PDF/SVG and its own full CSV,
  all metrics, training curves, p/q/Holm/CI tables and LaTeX tables.
- All ten primary PNG figures reproduced pixel-identically from their
  single figure CSV using redraw_csv.py (no sidecar/checkpoint/input data).
- Additional fixed RYRZ L7 case export checked (scatter/time-series/errors).
- Neural checkpoint replay on real-data smoke differed from archived
  predictions by at most 3.6e-15.
- Resume checked: 24/24 completed jobs skipped without retraining.
- Sources compile successfully.

## Environment

Python 3.12; PyTorch 2.14.1+cpu (temporary CPU installation for testing).
The user's pytorch_py3.14 environment was not directly available/tested.
Dependencies used:
- numpy: 2.3.5
- pandas: 2.2.3
- scipy: 1.17.0
- scikit-learn: 1.8.0
- matplotlib: 3.10.8
