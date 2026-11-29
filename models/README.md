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

An unsupervised K-Means pipeline that groups historical Melbourne property records by dwelling attributes and distance to the CBD. The companion labelled dataset is [published on Hugging Face](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering).

## Intended use

Use for classroom analysis, exploratory comparison of physical-property profiles and visualization of historical Melbourne records. A buyer, housing adviser or planner may use the groups as an initial way to describe patterns in this dataset.

**Out of scope:** property valuation, mortgage or credit decisions, investment recommendations, current market estimates, automated appraisal, or decisions about individual households. Cluster membership is not a measure of quality, affordability, safety or desirability.

## Model details

- **Algorithm:** K-Means with `k=4`, `n_init=20`, `random_state=42`.
- **Training data:** 12,078 cleaned historical records derived from Anthony Pino's Melbourne Housing Market dataset.
- **Preprocessing:** numeric fields are median-imputed and standardized; `Type` is one-hot encoded; PCA retains at least 95% of prepared feature variance; K-Means operates on the PCA representation.
- **Price:** excluded from all preprocessing and clustering; used only for post-hoc cluster profiling.
- **Library versions:** scikit-learn 1.4.2, pandas 2.2.2, NumPy 1.26.4, joblib 1.4.2.

## Input features

| Feature | Type | Unit / values | Preprocessing |
|---|---|---|---|
| `Rooms` | Numeric | Room count | Median imputation, then standard scaling |
| `Bedroom2` | Numeric | Bedroom count | Median imputation, then standard scaling |
| `Bathroom` | Numeric | Bathroom count | Median imputation, then standard scaling |
| `Car` | Numeric | Car-space count | Median imputation, then standard scaling |
| `Landsize` | Numeric | Square metres | Median imputation, then standard scaling |
| `HouseAge` | Numeric | Years at sale | Median imputation, then standard scaling |
| `Distance` | Numeric | Kilometres to Melbourne CBD | Median imputation, then standard scaling |
| `Type` | Categorical | `h` house, `u` unit, `t` townhouse | One-hot encoded; unknown categories ignored |

`Price`, address, suburb, council, latitude and longitude are not model inputs. Price appears only in post-clustering descriptive profiles; location coordinates remain available in the dataset for mapping.

## Output and clusters

The model returns an integer cluster ID. IDs are arbitrary and may change when the model is refit; the names below correspond to this released artifact.

| Number | Name | Size | Defining features (medians) |
|---:|---|---:|---|
| 0 | Outer-ring older spacious houses | 4,014 | House; 3 rooms; 586 m2 land; age 46; 13.4 km from CBD |
| 1 | Inner-ring older spacious houses | 2,143 | House; 3 rooms; 297 m2 land; age 107; 5.6 km from CBD |
| 2 | Outer-ring newer spacious houses | 3,203 | House; 4 rooms; 634 m2 land; age 37; 12.6 km from CBD |
| 3 | Inner-ring newer compact units | 2,718 | Unit; 2 rooms; 63 m2 land; age 32; 7.0 km from CBD |

## How to use

Install the compatible dependencies with `pip install huggingface_hub joblib pandas scikit-learn==1.4.2`, then download the trusted model artifact and predict one example:

```python
import joblib
import pandas as pd
from huggingface_hub import hf_hub_download

repo_id = "iaac-maai/day3-team5-melbourne-housing-clustering"
model_path = hf_hub_download(repo_id=repo_id, filename="melbourne_clustering.joblib")
model = joblib.load(model_path)

example = pd.DataFrame([{
    "Rooms": 3,
    "Bedroom2": 3,
    "Bathroom": 2,
    "Car": 1,
    "Landsize": 400.0,
    "HouseAge": 45.0,
    "Distance": 8.0,
    "Type": "h",
}])
cluster_id = int(model.predict(example)[0])
cluster_names = {
    0: "outer-ring older spacious houses",
    1: "inner-ring older spacious houses",
    2: "outer-ring newer spacious houses",
    3: "inner-ring newer compact units",
}
print(cluster_id, cluster_names[cluster_id])
```

This predicts a cluster assignment, not a price.

## Limitations and biases

The training sample is historical data scraped from public Domain.com.au results, not a census of Melbourne homes or transactions. It does not include rentals, every off-market property, every suburb, or current market conditions; sampling reflects what that website captured from 2016 to 2018. The cleaning process excludes records with missing sale price or year-built information and omits highly incomplete `BuildingArea`, which can bias the retained sample. Median imputation makes records with unknown numeric values look more typical and can obscure real variation. Standardization and PCA change the distances that K-Means sees. At k=4, the sampled silhouette is 0.22; k=2 scores 0.26 and the inertia curve has no sharp elbow. Four clusters are retained as a higher-detail descriptive cut through a continuum, not as four proven natural groups. Ward has silhouette 0.17 and ARI 0.43 against K-Means on a 4,000-row sample. Five 80% subsamples give ARI 0.97-0.98 against full-data labels; this measures repeatability at k=4, not that k=4 is the best choice. The groups and historical price summaries should not guide decisions about an individual property.

## Reproducibility

- [Course GitHub repository](https://github.com/iaac-maai/5-day3-assignment)
- [Clustering notebook](https://github.com/iaac-maai/5-day3-assignment/blob/main/notebook/unsupervised_learning.ipynb)
- [Companion Hugging Face dataset](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering)
- [Original Kaggle source](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market)

## Security note

The downloadable `.joblib` file uses Python pickle serialization. Loading a joblib artifact can execute arbitrary code. Only load files from a trusted source, and do not load an artifact you cannot verify.

## Licence and authors

Prepared by Team 5 (Breno, Diego, Sindhuja and Soumya) for IAAC AI Methods. Because the released model is derived from data under a ShareAlike licence, this release uses **CC BY-NC-SA 4.0**, matching the Kaggle source. The notebook/source code in the GitHub repository is MIT-licensed. The dataset licence does not grant rights to the original source beyond its terms.
