# Per-Expert Safety Divergence in Mixtral

This repository contains a minimal research prototype for analyzing
expert-conditioned safety behavior in the Mixtral-8x7B Sparse
Mixture-of-Experts (SMoE) model.

Focus:
- Instrumenting routing layers via forward hooks
- Logging expert selection and routing entropy
- Studying safety instability under prompt perturbations

Model:
mistralai/Mixtral-8x7B-Instruct-v0.1
