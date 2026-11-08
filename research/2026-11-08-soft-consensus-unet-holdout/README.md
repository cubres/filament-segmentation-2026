# Soft-consensus U-Net holdout — rejected

**Date:** 2026-11-08  
**Kernel:** [Additive scratch run, V1](https://www.kaggle.com/code/prvsiyan/a-thousand-quiet-threads)  
**Status:** Candidate rejected; live V17 notebook unchanged; no competition submission.

## Frozen split and method

The candidate trained on the 412-group training split and evaluated on 103 held-out physical-image groups. A reserved 192-image cohort remained untouched. It used random initialization and soft consensus masks from multiple annotation sets. No test labels or predictions were used to select the candidate.

## Result

- Candidate host-compatible PQ on the 103 development groups: **0.196158636**.
- The preserved ResNet34 baseline on the same groups: **0.235802984**.
- Paired difference: **−0.039644348 PQ**.
- The baseline had trained on the development groups, which favors the baseline; the candidate still lost by about 0.04.

The T4 run completed 412 optimizer steps in 127.76 seconds. Once the holdout comparison failed, the scratch run was cancelled before test inference. Kaggle acknowledged the cancellation. The 180-image output contract and fallback gates were not evaluated.

## Official state

The existing notebook remains prvsiyan/notebook24a4dce69e; latest completed public row checked was V17, submission 58068621, score **0.40**. No live notebook push or competition submission followed this experiment. The scratch kernel remains preserved and clearly separate from the scored notebook.

No test labels were read, and no competition score is attributed to this scratch experiment.
