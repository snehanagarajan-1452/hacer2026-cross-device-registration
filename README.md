# Classical versus Learned Local Features for Cross-Device Histopathology Registration

Code, saved results and figures for the HACER 2026 paper (Paper ID 190):

> S. Nagarajan, S. Patil, N. More, W. Saahil, T. Bameta, S. Rane.
> **Classical versus Learned Local Features for Cross-Device Histopathology Registration.** HACER 2026.

K J Somaiya School of Engineering, Somaiya Vidyavihar University · ACTREC, Tata Memorial Centre · Koita Centre for Digital Health, IIT Bombay

---

## What this repository shows

When the same tissue is digitized on two different devices, does a **learned** feature pipeline (SuperPoint, SuperGlue) align it more accurately than **classical SIFT**? We compare three pipelines, each differing from the previous one in a single component:

| Pipeline | Detector / descriptor | Matcher | Model |
|---|---|---|---|
| SIFT+RANSAC | OpenCV SIFT, 1,024 kp | NN + ratio 0.75 | similarity, RANSAC 3 px |
| SuperPoint+RANSAC | pretrained SuperPoint, 1,024 kp, sub-pixel refined | NN + ratio 0.75 | same |
| SuperPoint+SuperGlue | same keypoints | pretrained SuperGlue (indoor) | same |

**Reference-corrected benchmark.** Tiles from different devices are *not* pixel-aligned to begin with, so a standard synthetic-deformation benchmark mixes the error of the data with the error of the method. We:

1. warp each target-device tile with a **seeded synthetic deformation** φ (similarity + smooth elastic field), which gives exact ground truth;
2. estimate the **residual device offset N_d** of the undeformed pair with **ECC**, an intensity-based method that shares no component with the evaluated pipelines;
3. score TRE against **N_d ∘ φ** on a 32-px grid (256 points):  TRE = 1/N Σ ‖N_d(φ(xᵢ)) − T̂(xᵢ)‖₂.

## Main results (median TRE, px, reference-corrected)

| Device change | SIFT+RANSAC | SuperPoint+RANSAC | SuperPoint+SuperGlue | Residual offset removed |
|---|---|---|---|---|
| PLISM AT2 → GT450 (scanner) | **1.00** | 1.20 | 1.19 | 1.07 px |
| PLISM AT2 → iPhone 13 (smartphone) | **1.37** | 1.91 | 1.83 | 2.91 px |
| Canine CS2 → GT450 | **0.749** | 0.763 | 0.761 | 3.4 px |
| Canine CS2 → NZ 2.0-HT | **0.839** | 0.853 | 0.853 | 4.6 px |
| Canine CS2 → NZ S210 | **0.722** | 0.744 | 0.743 | 3.7 px |
| Canine CS2 → P1000 | **0.769** | 0.790 | 0.790 | 13.0 px |

* SIFT has the lowest median error in **all six** device changes: 16% lower (scanner) and 25% lower (smartphone) than SuperPoint+SuperGlue on PLISM. All 20 PLISM device-shift tests are significant after Holm correction (r = −0.46 to −0.81), and the result also holds on per-core medians.
* On the canine scanners the difference is statistically significant but **below 0.03 px**, so accuracy is effectively equivalent.
* SuperPoint+SuperGlue fails least often (1 failure, vs 7 for SIFT and 19 for SuperPoint+RANSAC).
* On a 4-core CPU, SIFT takes 86 ms per pair. SuperPoint+RANSAC takes 1.84 s and SuperPoint+SuperGlue takes 2.34 s.

![PLISM TRE](figures/plism_tre_boxplot.png)

---

## Repository layout

```
src/xdevreg/        deform.py      seeded synthetic deformation (exact ground truth)
                    reference.py   ECC device offset + plausibility rule
                    features.py    SIFT+RANSAC, SuperPoint(+sub-pixel)+RANSAC, SuperPoint+SuperGlue
                    metrics.py     raw and reference-corrected TRE
                    stats.py       Wilcoxon signed-rank, Holm, rank-biserial r
scripts/            prepare_plism.py / prepare_canine.py   step 1  data + pairing plan
                    device_offset.py                      step 2  ECC offset per pair
                    run_benchmark.py                      step 3  register + TRE
                    analyze.py                            step 4  tables and tests (seconds)
                    demo.py                               one-pair live demo
results/{plism,canine}/   pairing plans (with the paper's warp seeds), device offsets,
                          per-task TRE for all pipelines, summary tables
notebooks/          the original research notebooks (outputs kept as text)
data/sample/        four PLISM tile locations x 3 devices for the demo and tests
tests/              unit tests + a check that results/ reproduce Table 1
```

## Quick start

```bash
git clone <this repo> && cd <this repo>
pip install -r requirements.txt
git clone https://github.com/magicleap/SuperGluePretrainedNetwork   # pretrained SuperPoint/SuperGlue

python scripts/demo.py                         # AT2 vs iPhone 13, all three pipelines, ~5 s
python scripts/analyze.py --dataset plism      # reproduces PLISM Table 1 and all tests from results/
python scripts/analyze.py --dataset canine
pytest -q tests
```

<p align="center"><img src="figures/demo_LM_iphone13.jpg" width="100%"></p>
<sub>Red = reference (AT2), cyan = deformed target (iPhone 13). Gray means aligned.</sub>

## Full reproduction

**Data.**
* PLISM-sm (Ochi et al., *Sci. Data* 2024): place it at `data/PLISM_sm/<STAIN>/<DEVICE>/*.png`. Stains used: GIV, GMH, HR, KR, LM. Devices used: AT2 (reference), GT450, iphone13.
* Multi-Scanner Canine Cutaneous SCC (Wilm et al., BVM 2023): place the WSIs at `data/canine_scc/scc_<ID>_<scanner>.tif`.

```bash
python scripts/prepare_plism.py  --data-root data   # verifies your copy against the saved plan
python scripts/prepare_canine.py --data-root data   # ORB slide alignment + 2,036 matched tiles
python scripts/device_offset.py  --dataset plism  --data-root data --out results/plism/device_offset_rerun.csv
python scripts/run_benchmark.py  --dataset plism  --data-root data     # ~2.3 s / task on CPU
python scripts/run_benchmark.py  --dataset canine --data-root data
```

### Reproducibility notes
* **Warp seeds.** The PLISM pairing plan in the original notebook was seeded with Python's `hash()`, which changes from session to session. The seeds actually used in the paper are therefore stored in `results/plism/pairing_plan.csv`, and the scripts reuse them. New plans use `zlib.crc32`, which is stable.
* **RANSAC.** OpenCV's RANSAC draws from a process-global RNG that the paper runs did not seed. Re-running a single tile reproduces the SuperPoint and SuperGlue TRE exactly and the SIFT match count exactly. The SIFT TRE can still differ on a few tiles where RANSAC can settle on more than one consensus set. `run_benchmark.py` now seeds the RNG per task (`cv2.setRNGSeed(deform_seed)`), so reruns are order-independent. Aggregate medians are unaffected.
* **Environment used for the paper:** Python 3.10, OpenCV 5.0, PyTorch 2.14 (CPU), Intel 4-core CPU.

## Scope and limitations
The results apply to tile-level initial alignment (a small global warp), off-the-shelf pretrained weights on grayscale input, and the two datasets evaluated here. Learned features fine-tuned on histopathology, or detector-free matchers such as LoFTR and LightGlue, may close the gap. Extending to those, to the remaining PLISM devices and to larger non-rigid deformations is future work.

## Citation
```bibtex
@inproceedings{nagarajan2026crossdevice,
  title     = {Classical versus Learned Local Features for Cross-Device Histopathology Registration},
  author    = {Nagarajan, Sneha and Patil, Suchitra and More, Nilkamal and Saahil, Washim and Bameta, Tripti and Rane, Swapnil},
  booktitle = {HACER 2026},
  year      = {2026}
}
```

## Licences
This repository's code is released under the MIT licence (see `LICENSE`). SuperPoint and SuperGlue are **not** included: they are downloaded from [magicleap/SuperGluePretrainedNetwork](https://github.com/magicleap/SuperGluePretrainedNetwork) under that repository's own non-commercial research licence. The sample tiles in `data/sample/` come from PLISM (Ochi et al., 2024). Please cite the dataset papers when you use the data.
