# Research notebooks

These are the original notebooks behind the paper, run on Windows (Python 3.10, OpenCV 5.0, PyTorch 2.14 CPU). Text outputs are kept so the numbers can be checked against the paper; images were removed to keep the repository small. The scripts in `../scripts` are a cleaned, tested equivalent.

| Notebook | Purpose | Paper section |
|---|---|---|
| 01_plism_data_inspection | tile inventory, SSIM / colour shift between devices | 3.1 |
| 02_plism_pairing_and_deformation | synthetic deformer, pairing plan, pilot | 3.2 |
| 03_plism_benchmark_reference_corrected | sub-pixel SuperPoint, ECC offsets, main run, robustness, indoor vs outdoor weights, ECC known-shift test, per-core test, runtime | 3.2–4.4 |
| 04_plism_reference_qc_and_tables | plausibility rule, Table 1 (PLISM), Holm tests, sensitivity | 3.3, 4.2–4.4 |
| 05_canine_slide_alignment_and_tiles | ORB slide alignment, exclusions, 2,036 matched tiles | 3.1 |
| 06_canine_benchmark_reference_corrected | canine offsets, main run, QC, Table 1 (canine), per-specimen tests | 4.1–4.4 |

The notebooks expect `dataset/PLISM_sm`, `canine_registered_tiles/`, `outputs/` and `SuperGluePretrainedNetwork/` in the working directory.
