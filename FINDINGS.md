# Identity is not guaranteed by an unpaired flow

This is a bounded application audit of rectified-flow training on actual UCI handwritten digits, not a reproduction of the paper's image benchmarks or a new general-purpose transport method.

At the registered16Euler-call budget on all1797official heldout images, averaged over four frozen training seeds:

| Training pairing / information | Fixed classifier accuracy |
|---|---:|
| Unrestricted pairs |14.33%|
| Same-class pairs; no inference labels |84.42%|
| Same-class pairs plus true inference label |97.89%|
| Rotated input, no transfer |10.13%|
| Known exact inverse rotation, no neural flow |94.77%|

Same-class minus unrestricted is +70.09percentage points. The four seed differences are +70.90,+69.84,+68.22,+71.40points. The class-stratified heldout-image bootstrap interval is[+68.42,+71.76]points. It conditions on the four fitted models and this split; it does not capture training-seed uncertainty or new-domain generalization. Training labels are additional supervision. The label-conditioned control additionally sees the true digit label at inference, so its result is not an unsupervised comparison.

The known inverse rotation exactly reconstructs the original pixels, has zero pixel reconstruction error, and is much cheaper than the neural flow. Its classifier score is below100% because the fixed classifier itself errs on original digits. The label-conditioned arm can score higher by producing classifier-friendly prototypes; that does not establish better image quality than the original image. Do not interpret the classifier proxy as a human judgment or marginal-distribution guarantee.

## What actually ran

Paper protocol6e4e699, runner424a4ed, paired analysis2e3b3cb, before training. Execution79b520ce5014e8701ea85b0d9016f53d3e6c8f64. Twelve final models, each4000Adam steps/batch128, no early stopping or test-based selection. All official3823train/1797test rows retained; the UCI source describes separate train/test writers. The source domain is an authored clockwise90degree pixel permutation. This is not a naturally observed domain shift. Same-class training excludes matching image identity.

The unchanged faculty-linked MLP and loss classes were loaded at pin14b4925ad90abdadaca1f7b5caba5555b84e810a. Straight interpolation and Euler/Heun loops are our explicit implementations. The full package/pipeline was not run. Torch2.2.2 differs from the package's declared>=2.5 requirement; selected components passed forward/loss/gradient preflight and actual heldout replay. No GPU, reflow, diffusion checkpoint, CIFARtraining or FID evaluation was used.

Independent float64NumPy replay checked all saved checkpoints'96Euler conditions and24Heun references on all1797images, plus all saved predictions and metrics. Worst Euler pixel-coordinate difference was2.222e-6. This is a saved-weight replay, not independent retraining or an exactODEoracle. The first validator failed on a bytes/string delimiter in its own CSV parser before numerical checks; the corrected validator passed without changing any scientific output.

## Application and limitations

A digit-transfer desk will show all heldout endpoints, original/inverse references, classifier disagreements, NFEcurves and source-bound export. Full128step traces exist for64rows selected by a fixed SHA256rule in the runner before execution; this is a visualization subset, not the evaluation denominator. All1797heldout endpoints remain available. Browser inference must be validated before it is described as the trained model.

The experiment demonstrates the role of semantic training information in this specific transform/data/model budget. Unrestricted rectified flow was not designed to guarantee per-image digit identity, so its low identity score is not evidence that the original algorithm is broken. Same-class pairing is not claimed as novel. Unknown transformations, unlabeled data, larger images, more training and perceptual realism remain untested.
