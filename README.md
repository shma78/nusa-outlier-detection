# Outlier Detection with Neural Network Null Space Analysis

A graduate final project exploring neural network null-space analysis for out-of-distribution detection on CIFAR-10.

**Author:** Shideh Maleki · Graduate Data Mining final project

## What I worked on

- Extracted features with a pretrained WideResNet50-2 model.
- Implemented an MLP classifier and projection-based NuSA-style scores.
- Explored known versus held-out image classes and compared training configurations.

## Getting started

Create a Python environment, install the dependencies with `pip install -r requirements.txt`, and open `nusa_outlier_detection.ipynb` in Jupyter or Colab. Run cells in order. A GPU is recommended for training. CIFAR-10 downloads through torchvision.

## Notes

This is an exploratory course project inspired by neural network null space analysis (NuSA), not a validated reproduction. The projection term is computed inside torch.no_grad() in the original code and therefore does not contribute gradients during optimization. The ROC/PR demonstration uses random scores and is not evidence of detector performance. No claim of improved accuracy or reliable OOD separation is made. The original notebook is preserved for transparency; a rigorous evaluation would require changes.

This repository documents coursework and hands-on experiments, not a peer-reviewed result or a claim of a novel method.
