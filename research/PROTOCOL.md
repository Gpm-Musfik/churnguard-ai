# Research protocol and thesis roadmap

**Working title:** An Explainable and Cost-Sensitive Machine Learning Framework for Customer Churn Prediction and Retention Planning.

## Research questions
1. Which of six candidate models achieves highest cross-validated average precision on each dataset?
2. Does independent sigmoid recalibration improve held-out Brier score and reliability relative to uncalibrated probabilities?
3. How do validation-derived cost-sensitive thresholds compare with the default 0.5 threshold under predefined error costs?
4. What predictors contribute to discrimination, and how do error rates vary across available demographic groups?
5. How sensitive is simulated campaign contribution margin to effectiveness, costs and available capacity?

## Experimental protocol
Predefine metrics, feature exclusions, seed (42), cost ratios and candidate hyperparameters. Train separate models per dataset. Use group-stratified splits to avoid identical feature vectors crossing partitions; note that this cannot rule out unknown repeat customers or temporal leakage. Select by average precision (AP, not trapezoidal PR area). Report ROC-AUC, AP, accuracy, recall, precision, F1, MCC, Brier and confusion matrices. Compare calibrated versus raw Brier and calibrated threshold versus 0.5; compute weighted cost as C_FP × FP + C_FN × FN. The included bootstrap intervals are conditional on the selected fitted model, not uncertainty across all model training processes. CV SD is descriptive, not a confidence interval. Do not claim superiority based on small metric differences. Subgroup results are exploratory; report counts and uncertainty before fairness claims. Global permutation importance is held-out predictive association, not causality. Avoid consulting test importance to revise the current experiment.

## Thesis work still required
- Literature review and explicit research gap; verify original dataset provenance and label definitions.
- Execute full grid runs on both original datasets. Record checksums, software versions, runtime, fixed protocol and results. Repeat with predefined alternate seeds or nested CV to quantify model-selection variability; do not select seeds based on performance.
- Add feature ablation and sensitivity analyses, including comparison of class-weight settings, possible leakage proxies, and optional SMOTE inside training folds. Add SHAP if suitable for final estimator and explain background selection. Current implementation does not include SHAP, SMOTE, Optuna, XGBoost, LightGBM, or CatBoost.
- Test calibration with reliability diagrams and Brier differences. Evaluate several predefined cost ratios using validation only. Use independent test results and acknowledge limitations.
- Compare both datasets at the level of methodology, not direct model transfer or equivalent prediction horizons. Where available, use chronological validation on new operational data.
- Evaluate campaign assumptions across a grid of hypothetical effects. A real randomized experiment or credible causal study with treatment labels is necessary for uplift estimation and verified return on investment.
- Conduct browser, security, load and user acceptance tests before deployment. Add authentication and privacy safeguards. No production deployment is implied.

## Suggested thesis chapters
Introduction; related work; data and preprocessing; experimental methodology; system design; results and discussion; ethical considerations and limitations; conclusion. Results sections must reflect actual executed experiments, not demo scores or invented findings. Academic novelty and eligibility require supervisor review.
