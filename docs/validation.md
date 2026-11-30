# Local validation record

Environment: CPU, PyTorch 2.10.0, torchvision 0.25.0 (CPU builds).

- Python module compilation: passed.
- Unit tests: 8 passed, including full paper tensor dimensions, literal squared-distance loss, paired CSI perturbations, and the CUB file-format loader on a generated fixture.
- End-to-end integration: passed. All nine methods completed training and evaluation on the small CPU test configuration; CSV files, checkpoints, ROC, figures and tables were generated and checked. Receiver mode probabilities summed to 100%.
- Hard-index distortion includes a runtime upper-bound assertion for nonnegative active prototypes.
- Not exercised: the real CUB-200-2011 dataset, CUDA, AlexNet LPIPS, and the full five-seed paper configuration. No numerical reproduction of the manuscript is claimed.
