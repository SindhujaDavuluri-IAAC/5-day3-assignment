---
language:
  - en
license: cc-by-nc-sa-4.0
library_name: scikit-learn
tags:
  - clustering
  - k-means
  - melbourne
  - iaac-maai
datasets:
  - iaac-maai/day3-team5-melbourne-housing-clustering
---

# Melbourne Housing Physical-Property Clustering (Team 5)

An unsupervised K-Means pipeline that groups historical Melbourne property sales by physical features and distance to the CBD. The companion dataset with labels and coordinates is [published here](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering).

## Intended use

Use for classroom analysis, exploratory comparison of dwelling/property profiles, and visualization of historical Melbourne sales. A buyer, housing adviser or planner may use the broad groups as a starting point for describing physical types of records in this dataset.

**Out of scope:** property valuation, mortgage or credit decisions, investment recommendations, current market estimates, automated appraisal, or decisions about individual households. Cluster membership is not a measure of quality, affordability, safety or desirability.

## Model details

- **Algorithm:** K-Means with `k=4`, `n_init=20`, `random_state=42`.
- **Preprocessing:** median imputation and standardization for numeric features; one-hot encoding of property type; PCA retaining at least 95% of variance; K-Means on PCA coordinates.
- **Inputs:** `Rooms`, `Bedroom2`, `Bathroom`, `Car`, `Landsize`, `HouseAge`, `Distance`, and `Type`.
- **Price:** held out of all preprocessing and clustering; included only as a post-hoc dataset profile.
- **Training data:** 12,078 cleaned historical sales derived from Anthony Pino's Melbourne Housing Market dataset.
- **Library versions:** scikit-learn 1.4.2, pandas 2.2.2, NumPy 1.26.4, joblib 1.4.2.
- **Cluster IDs:** arbitrary and may change after retraining. The corresponding dataset provides physical-profile names and the PCA/t-SNE visualization coordinates.

At k=4, sampled silhouette is 0.22; k=2 scores 0.26, and the inertia curve has no sharp elbow. We retain k=4 as a deliberate higher-detail descriptive cut, not as the numerical winner or a claim of four natural groups. If separation alone were the priority, k=2 would be preferred. Ward has silhouette 0.17 and ARI 0.43 against K-Means on a common 4,000-row sample. Five 80% subsamples have ARI 0.97-0.98 against full-data assignments; this supports repeatability at k=4, not its superiority over other k values.

## Reproducibility

- [Course GitHub repository](https://github.com/iaac-maai/5-day3-assignment)
- [Clustering notebook](https://github.com/iaac-maai/5-day3-assignment/blob/main/notebook/unsupervised_learning.ipynb)
- [Companion Hugging Face dataset](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering)
- [Original Kaggle source](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market)

## Security note

The downloadable `.joblib` file uses Python pickle serialization. Loading a joblib artifact can execute arbitrary code. Only load files from a trusted source, and do not load an artifact you cannot verify.

## Licence and authors

Prepared by Team 5 (Breno, Diego, Sindhuja and Soumya) for IAAC AI Methods. Because the released model is derived from data under a ShareAlike licence, this release uses **CC BY-NC-SA 4.0**, matching the Kaggle source. The notebook/source code in the GitHub repository is MIT-licensed. The dataset licence does not grant rights to the original source beyond its terms.
