# Prospective digit-identity transfer audit

Frozen before training or evaluating any model. This extends the application/evaluation of rectified-flow training; no new general-purpose algorithm or theorem is claimed.

## Question and data

Can same-class training pairs improve digit identity after a learned 90-degree image-domain transfer, compared with unrestricted pairs at the same optimization budget? Is a label-conditioned model stronger? A known inverse rotation is an explicit cheap baseline and must remain prominent.

Use UCI Optical Recognition of Handwritten Digits, DOI10.24432/C50P49, CC BY4.0. Preserve official optdigits.tra (3823 rows) and optdigits.tes (1797 rows), 64 integer pixel counts0..16 plus class0..9. The UCI page describes different writers in train/test. No re-split or favorable subset. Normalize pixels by16. Source domain is a clockwise90degree rotation of each 8×8 image; target domain is the original upright image. Rotation is a pixel permutation. No test image enters training, model selection or pairing. Dataset acquisition/inventory is metadata-only; no classifier or transfer outcome inspected before freeze.

## Three training arms / four seeds

Seeds0,1,2,3, each with4000Adam steps, learning rate1e-3, batch128, float32CPU, oneTorchthread. No early stopping, hyperparameter search, rerun after looking at outcomes, augmentation, reflow or distillation. Use the unchanged MLPVelocity implementation at faculty-linked repository lqiang67/rectified-flow pin14b4925ad90abdadaca1f7b5caba5555b84e810a: 64input pixels plus scalar time, hidden[128,128],64output. Use the unchanged RectifiedFlowLossFunction MSE and explicit straight interpolation/displacement from paperEquation1; do not claim a full package/pipeline reproduction. The third arm uses the unchanged MLPVelocityConditioned with10one-hot labels and same hidden widths. This has more input parameters and requires a true label at inference, so is not a resource/information-equivalent unsupervised comparator.

1. independent: source row drawn uniformly; target row drawn independently, excluding the same row identity.
2. same_class: identical unconditioned architecture/initialization, but target drawn from the source class, excluding same identity. Training labels are extra supervision. No labels supplied at inference.
3. conditioned: same-class pairs, one-hot true class supplied during training and inference. This is a supervised upper control, not the proposed main intervention.

Align source-row/time random streams across arms for each seed. Target ranks use an independent aligned uniform stream mapped into either the full training pool or same-class pool, then advance by one on an identity match. Torch initialization seed fixed per model; same-class and independent start byte-identically. Times uniform0..1. Save final state dictionaries and full loss checkpoints, not a selected best model. Save pairing hashes and row/time stream hashes for verification. No raw-data shape mismatch is silently corrected.

## Evaluation and baselines

Fit one fixed multinomial LogisticRegression(C=1,solver='lbfgs',max_iter=2000,random_state=0) on all upright training images, no test tuning. No standardization beyond division16. Classifier measures one proxy for identity and may err even on original images. Preserve and report convergence warnings; stop classification primary if the classifier is not fitted, rather than replacing it with a better model.

Evaluate all1797test images for every model/seed at Euler NFE1,2,4,8,16,32,64,128. No clipping during integration or numeric evaluation. Display clips only for pixel rendering and must distinguish that from saved numeric values. Baselines: classifier on rotated source; classifier after exact inverse rotation (equal to original upright test). A learner is not preferable when the inverse is known.

Primary: paired classification accuracy difference, same_class minus independent, at NFE16, averaged over four fixed seeds. Report all four seed differences and mean, all1797per-image paired results. Bootstrap test identities stratified by class with2000draws/seed883; models held fixed, so the interval does not represent training-seed or broad-domain uncertainty. Do not treat repeated seed/image outcomes as independent samples. Conditioned comparison and inverse baseline must also be visible; no claim beyond that information setting.

Secondary: allNFEcurves; per-digit accuracy/confusion; pixelMSEto corresponding upright test image (paired evaluation only); squared displacement cost from rotated input; empirical discrete velocity variation using the128stepEulertrajectory. Retain actual test-row outputs for all settings. Reference solver: Heun128steps/256NFE; doubled Heun256steps/512NFE. Report endpoint RMS difference and compare Euler errors to the doubled reference. This reference is a numerical diagnostic, not exact-flow ground truth; lack of convergence is visible, no tolerance-based model/seed replacement. NoFID, image-realism, formal marginal-preservation or new optimal-transport claim.

## Independent checks / publication

Check every source hash and train/testshape, integer-range/labels, rotation/inverseexactness, no split contamination. Independently reproduce heldout predictions from saved checkpoints, loss-definition equivalence and scalarEuler/Heunrecurrences; verify all saved metrics/primary bootstrap. Training reproducibility may be tested on a fixed short synthetic preflight without test outcomes; no training rerun is implied by heldout replay. Save failures, preserve first outputs, terminal manifest and exact environment.

Application: a digit-transfer desk showing actual heldout source, learned result and known-inverse reference, per-case classifier disagreements, all accuracy/NFEcurves, and source-bound export. If browser weight export is implemented, validate its forward/integration outputs against savedTorchresults; otherwise label any sandbox as a separate authored demonstration. No invented live model or hidden preview limitations. Native phone/keyboard/error/export checks, GitHubrepo, Pagesartifact/head/local/hosted byte equality before completion. All source/dataset attribution retained.

No outreach. Faculty homepage asks graduate applicants not to email directly; record that route independently from research progress.
