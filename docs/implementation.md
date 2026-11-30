# Implementation notes

## Equation and algorithm mapping

| Manuscript element | Implementation |
|---|---|
| (3)–(5), (39)–(41) | `Knowledge`, active mask, prototype means |
| (6)–(9), (36)–(45) | `Concepts`, cosine alignment, soft prototype |
| (10)–(20), (46) | `CVAE`, nested prefix, complex packing, normalized channel streams |
| (21)–(33) | `IndexCodec`, `System.infer`, receiver modes and explanation metrics |
| (47)–(50) | `System.protection`, soft semantic cost plus cross entropy |
| (51)–(57), (65) | `objective`, `generative_loss`, frozen evaluator gradients |
| (58)–(64) | `Knowledge.refresh(adapt=True)`, reserved ID activation |
| Algorithm 1 | `train_system` stage loop, prototype refresh and validation checkpoint selection |
| (66)–(68) | `experiment_rows`, matched bandwidth, frozen independent evaluator |

## Explicit implementation decisions

- PyTorch uses zero-based identifiers; CUB class labels are converted from 1-based labels. Slots 0–149 start active. The codec is trained over all 256 slots; unseen labels later activate slots 150–199. The KB exists once in the simulation to represent the synchronized copies at both ends, rather than simulating the reliable control link.
- ResNet-18 uses a linear semantic projection, a 1×1 attribute head followed by global average pooling and sigmoid, and a source-class classifier. ResNet-34 is independently trained on official training images from all 200 classes and evaluated on disjoint official test images. The independent attribute head supplies SemSim. Default initialization is random because pretrained weights were not specified. Optional ImageNet initialization is available for the source backbone; dataset overlap considerations apply if enabled.
- CVAE is a four-stage strided convolutional encoder, MLP Gaussian posterior and transposed-convolution decoder. Hidden width 32, MLP width 512. A learned MLP index decoder (hidden width 256) receives real/imaginary received symbols, estimated CSI, and regularized coherent-equalization features (denominator |ĥ|² + 0.001). The index encoder is a learned complex codebook. Latent recovery uses a width-512 MLP, padded received and regularized-equalized symbols, estimated CSI, and the rate ratio, setting untransmitted recovered coordinates to zero. These layer details fill unspecified architecture choices.
- The channel samples one normalized scalar block-fading coefficient per image and per stream, independent across streams. Noise is complex circular Gaussian. The index stream is normalized over all codewords; the latent stream uses the minibatch estimator of the expected power in Eq. (15). No normalization side information is transmitted. Exact original normalization statistics were unavailable. Paired evaluations reset random seeds and use separate generators for the two streams; CSI error draws are consumed even when variance is zero, preserving matched fading and noise for the CSI sweep; reference models with different stream structures cannot be paired symbol-for-symbol.
- The default 200 epochs apply to joint training. The durations of the three pretraining stages and evaluator training are not reported separately in the manuscript; this implementation uses 20/20/40 and 50 epochs respectively, with patience 15 and fresh AdamW optimizers and cosine schedulers. Channel families and supported rates are sampled uniformly by batch, SNR uniformly per example. CVAE pretraining resamples an index-only budget uniformly among reconstruction-capable budgets, because no reconstruction information is transmitted at the index-only point.
- Squared Euclidean distances in Eqs. (37), (52), and (53) are summed across feature/pixel components per example and averaged over the batch, following the literal equations. KL is summed over latent components and averaged over samples. `distance_reduction: mean` is an optional alternative for controlled experiments, not the default paper configuration. Gated recovery losses are batch means with zero contribution for failed training gates. The KL term is not gated. The discrete selected index has no straight-through gradient estimator. Gradients from generation and explanation losses through recovered images are retained while the semantic and explanation network parameters are held fixed during those forwards.
- The semantic index cost uses Eq. (48) exactly, i.e., no extra cost for inactive IDs. Their posterior probability is not reassigned to active IDs. The index cross-entropy still penalizes incorrect IDs. An inactive received ID causes fallback. Hard-distortion metrics explicitly exclude inactive decoded IDs and report the number of active decodes and errors; error-only and soft costs are also reported, with inactive counts and an explicit hard-distortion upper bound for nonnegative prototypes. This avoids confusing different denominators.
- During joint training the transmitter selects the highest-scoring active ID even when its open-set score falls below the threshold, as in Algorithm 1. During inference, rejected inputs are not considered transmitted (a batched counterfactual channel forward is computed for implementation convenience, then masked from transmitted-index metrics). All receiver outputs for fallback are placeholders excluded from recovered-image metrics. The paper's explanation verification score is reported, not used as an additional receiver gate.
- The configured thresholds are the exact reported values. `threshold_audit` measures validation known/pseudo-unknown acceptance using leave-one-entry-out scoring without tuning on the target set. It does not assert that these fixed thresholds are optimal in this implementation. The original calibration objective is unspecified.
- Fixed class partition and disjoint image splits are recorded in a manifest. Image-level attributes are used for prototype means, and unseen support data are never used for source communication training. No held-out evaluation labels or attributes influence communication-model inference. Ground truth is used only in metric computation. The evaluator is separate from the communication optimizer.
- `no_reliability` removes index confidence and latent reliability gates at inference while retaining active-index validation and transmitter rejection. The manuscript does not specify the precise ablation decision rule. The remaining three ablations set exactly one manuscript loss/alignment weight to zero. All are retrained separately.
- External references are not claimed as exact reproductions. `deepjscc_reference` is a rate-adaptive convolutional JSCC autoencoder; `cvae_reference` is a variational version without class knowledge; `ldm_reference` uses a compact conditional latent diffusion module with a 10-step schedule; `skb_reference` uses the source classifier for direct knowledge selection, no explanation alignment, no semantic cost or explanation-consistency objective, and no confidence-based receiver switching. These are executable reference families, not substitutes for official external code when reporting comparisons.

## Metric denominators

- Classification accuracy: independent evaluator label accuracy over all presented images, including fallback and transmitter rejection as failures.
- Decoded-class accuracy: received identifier mapped to class, with invalid/rejected samples as failures.
- Index accuracy: correct physical index decoding among accepted/transmitted inputs; not source class accuracy.
- Hard index distortion: average over transmitted inputs for which an active ID was decoded; error-only mean additionally restricts to wrong IDs. Soft index distortion: posterior-weighted Eq. (48) over transmitted inputs. These distinct measures should not be interchanged.
- Semantic similarity: independent attribute predictions compared with the true class prototype, on recovered samples only. Fixed source prototypes are shared across reference methods; unseen prototypes are computed from the corresponding few-shot supports.
- Explanation similarity: cosine similarity of source/recovered explanation vectors; prototype explanation consistency is separately reported. These are not independent explanation-faithfulness tests.
- PSNR: per-image RGB mean squared error and data range 1; SSIM: RGB with data range 1; LPIPS: AlexNet with inputs mapped to [-1,1]. Metrics are computed on recovered samples only. Coverage is recorded with each metric.
- Open-set AUROC: negative maximum alignment score as the unknown score; the operating threshold is separately evaluated.
- Receiver mode rates: denominator is all presented inputs, including transmitter rejection in fallback. A separate rejection percentage is reported.
- Seen/unseen harmonic means: computed independently within each seed, then aggregated across seeds.

## Verification boundary

No exact numerical reproduction is asserted without the original logs/checkpoints and a full dataset run. Unit tests cover power normalization, noise variance, data partition separation, reserved identifier expansion, objective gradients, inference mode selection, paper hyperparameters, and paper-size tensor shapes. The integration test runs the pipeline on a tiny artificial dataset to exercise training, checkpointing, inference, all nine methods, metric export and figure generation. The artificial data are isolated in the test configuration and are not paper results.
