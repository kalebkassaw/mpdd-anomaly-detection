# Overview

We wish to classify good versus bad parts for a black bracket in the [Metal Parts Defect Detection dataset](https://github.com/stepanje/MPDD).

# Why this setup?

**Notes about the part**:
- This part is a black bracket that is somewhat reflective, raising the difficulty of background removal techniques.
- The part is in front of a green screen.
- Example defects given are (extra) holes and scratches.

**Anomaly detection versus other types of detection/classification**:
The nature of "segment good and bad" is a somewhat ill-suited problem for classification.
 
There is a relatively known space of good examples and an extremely large and largely unknown space of bad examples. There is an infinite number of things that can go "wrong" with parts, with varied shapes and sizes. It is far more likely to overtrain on anomalous images than to have a classifier that's truly robust to good and bad images.

We therefore focus on methods that rely on clean data alone to avoid this problem.

**`anomalib` in particular**:
`anomalib` is a library that is open-source and Apache-2.0 licensed. It is free for use and distribution.

The models within are well-suited to train on a Mac from a few years ago, the runners require little setup beyond use of a few functions, and the output model checkpoints can work natively with PyTorch and ONNX.