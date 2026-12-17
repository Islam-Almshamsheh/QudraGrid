# TabPFN-2.5 — Unexecuted hypothesis (not an algorithm result)

**Family:** Pretrained tabular foundation-model approach for regression. **Status: NOT RUN in the supplied project evidence.** No MAE, RMSE, checkpoints, or claimed accuracy should be attached to TabPFN. A conditional example script exists in `QudraGrid_Algorithm_Files.zip` only for exploratory feasibility; neither inclusion of that script nor general benchmark literature makes it an executed QudraGrid result.

**Rationale if studied later:** compare pretrained tabular priors with tree boosting and tabular neural network training on 23 engineered features. Practical constraints include GPU/memory, dependency compatibility, rights/terms for the specific model weights, data volume (original-label tabular rows = 21,045, not merely 735 forecast origins), and non-IID overlapping horizon rows.

**Required before inclusion:** explicitly version and log the exact code and weights, use only chronological development training/validation, preserve 30-day horizons and original-only labels, log each experiment and all actual predictions, and never reuse already-observed final Test results for tuning. With the December 19 course deadline, prioritize the verified deployed application and documentation over this unexecuted optional extension.
