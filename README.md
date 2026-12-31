# Digit Transfer Desk

[Open the interactive study](https://harsh23kashyap.github.io/digit-transfer-desk/)

A real-data application audit of rectified-flow training, with a browser workbench that runs the saved models locally.

**Finding:** on an authored 90-degree rotation of actual UCI digits, same-class training pairs improve a fixed classifier's heldout accuracy from 14.33% to 84.42% at 16 Euler calls, averaged over four frozen seeds. Training labels add supervision. The known inverse rotation is pixel-exact, cheaper and reaches 94.77% with the same imperfect classifier. The true-label-conditioned model is an information-rich control, not an unsupervised alternative. See [FINDINGS.md](FINDINGS.md).

## Application

All 1,797 official test rows, 12 models and eight saved call budgets are available. Source, learned output and exact inverse remain side by side. The local 8×8 editor runs actual exported neural weights; input stays in the browser. User input/results are exported separately from saved scientific cases. Display clipping does not change numeric outputs.

```sh
python3 -m http.server 4424 --directory website
```

Open http://localhost:4424/. The static site needs no API key, model server, framework build or external CDN.

## Evidence and checks

Protocol6e4e699; runner424a4ed; analysis2e3b3cb before training. Execution79b520ce5014e8701ea85b0d9016f53d3e6c8f64. All12final models retained after4000Adam steps each. Official3823train/1797test split unchanged; no test-based selection. Independent float64NumPy replay covers all96Euler conditions and24Heun references on all1797test images. Separate primary-count/bootstrap reconstruction passes.

The browser compiler passes2304case integrations across all12networks atNFE1/16/128 on64preselected rows. It matches every checked classifier verdict. That is a subset check; the independent saved scientific endpoint replay covers all1797rows. No exactODE or human-perception claim follows.

Public checks require Python3.11+ standard library and Node22:

```sh
python3 study/check_release.py
node study/check_browser.mjs
```

The release checker independently parses retained NPZ arrays without NumPy, compares every endpoint byte to the website binary, and checks all source/scientific/release hashes. CI does not retrain models.

## Full reproduction

Use an isolated Python3.11environment and requirements.txt. Acquire the official UCI dataset archive linked in SOURCE_MANIFEST.json and place optdigits.tra/optdigits.tes in sources/. Their hashes must match. Clone https://github.com/lqiang67/rectified-flow into sources/upstream and checkout14b4925ad90abdadaca1f7b5caba5555b84e810a. The study imports unchanged standalone MLP/loss classes; it does not instantiate or reproduce the full package. Torch2.2.2 differs from that package's declared>=2.5requirement; selected components passed preflight and independent actual replay.

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The scientific runner refuses to overwrite an existing execution. To reproduce training, use a fresh disposable copy with a newly empty results/ directory, preserving the delivered results separately. Run study/run.py, then study/validate.py, study/analyze.py, study/check_analysis.py and study/project_site.py with the isolated interpreter. Set OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,VECLIB_MAXIMUM_THREADS=1. This is CPU-only. Do not overwrite first results to make a check pass.

The first validator attempt failed on its own bytes/string CSV delimiter before numerical checks; its log is preserved privately. Correcting the validator did not change models or scientific outputs. The terminal manifest binds all first-run artifacts.

## Sources and rights

- Liu, Gong and Liu, [Flow Straight and Fast](https://arxiv.org/abs/2209.03003v1), foundational2022preprint, all41pages read. This is not a claim to have reproduced its final conference benchmarks.
- Qiang Liu, Runlong Liao, Bo Liu and Xixi Hu, [PyTorch RectifiedFlow](https://github.com/lqiang67/rectified-flow), MIT, pinned as above. See THIRD_PARTY_NOTICES.md.
- Alpaydin and Kaynak, [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),1998, CC BY4.0. Displayed digits are normalized, rotated or learned transformations; attribution/license applies to those adaptations.

No novel same-class pairing algorithm, general domain-transfer gain, CIFARtraining, FIDresult or formal marginal-preservation theorem is claimed. The bootstrap conditions on four fitted models. Known transforms should use the cheap exact inverse. Manual spoken-screen-reader, exhaustive contrast, OS reduced-motion and performance audits remain incomplete.
