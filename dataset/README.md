---
language:
  - en
license: cc-by-nc-sa-4.0
pretty_name: Melbourne Housing Market with Exploratory Clusters
size_categories:
  - 10K<n<100K
tags:
  - iaac-maai
  - melbourne
source_datasets:
  - original
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/melbourne_house_prices_with_clusters.csv
---

# Melbourne Housing Market - cluster-labelled dataset

A cleaned, exploratory clustering of Melbourne housing sales derived from Anthony Pino's [Melbourne Housing Market on Kaggle](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market). The source data were scraped from publicly available Domain.com.au listings. Each row is one historical sale record. The CSV has 12,078 rows and preserves cleaned source columns while adding K-Means labels and visualization coordinates. The downloadable CSV is published on [Hugging Face](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering).

## The clusters

K-Means with k=4 was fit to standardized physical/property features and distance to the CBD. Sale price was excluded from clustering inputs and used only for the post-hoc price profile below. Cluster numbers are arbitrary.

| Number | Name | Size | Defining features (medians) | Figure reading |
|---:|---|---:|---|---|
| 0 | Outer-ring older spacious houses | 4,014 | House; 3 rooms; 586 m2 land; 46 years old; 13.4 km from CBD | A broad house group with overlap against other house groups, so boundaries are approximate. Median historical price: AUD 791,000. |
| 1 | Inner-ring older spacious houses | 2,143 | House; 3 rooms; 297 m2 land; 107 years old; 5.6 km from CBD | An older, closer-in house profile; PCA shows broad overlap rather than a sharply isolated group. Median historical price: AUD 1,269,000. |
| 2 | Outer-ring newer spacious houses | 3,203 | House; 4 rooms; 634 m2 land; 37 years old; 12.6 km from CBD | Larger, relatively newer houses; t-SNE emphasizes local neighborhoods and is not a global distance map. Median historical price: AUD 1,250,000. |
| 3 | Inner-ring newer compact units | 2,718 | Unit; 2 rooms; 63 m2 land; 32 years old; 7.0 km from CBD | Compact units form a distinct physical profile; t-SNE position indicates local similarity only. Median historical price: AUD 590,000. |

These groups summarize a continuum, not a validated taxonomy. Prices are historical medians and were not model inputs. The silhouette is higher at k=2 (0.26) than k=4 (0.22); k=4 is a deliberate higher-detail summary, not the numerical winner or a claim of four natural types.

### Figures

![K selection diagnostics](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering/resolve/main/figures/23_k_selection_elbow_silhouette.png)

The inertia curve has no sharp elbow. If separation alone were the priority, k=2 would be preferred.

![PCA and t-SNE cluster projections](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering/resolve/main/figures/24_pca_and_tsne_clusters.png)

PCA displays broad overlap; t-SNE emphasizes local neighborhoods. Neither projection supplies external validation.

## Columns

The CSV includes cleaned Kaggle fields and engineered cleaning features. The columns below are the main model inputs and required outputs; other cleaned source/engineered columns (for example `Suburb`, `Address`, `Date`, `CouncilArea`, `Latitude`, `Longitude`, `Regionname`, `SaleYear`, and `SaleMonth`) are preserved for context and EDA.

| Column | Meaning | Role |
|---|---|---|
| `Rooms` | Number of rooms | Clustering input |
| `Bedroom2` | Scraped bedroom count | Clustering input |
| `Bathroom` | Number of bathrooms | Clustering input |
| `Car` | Car spaces | Clustering input |
| `Landsize` | Land area in square metres | Clustering input; median-imputed for distance calculations |
| `HouseAge` | Age at sale in years | Clustering input |
| `Distance` | Distance to Melbourne CBD in kilometres | Clustering input |
| `Type` | Property type (`h`, `u`, `t`) | Clustering input, one-hot encoded |
| `Price` | Historical sale price in AUD | Post-hoc profile only; not a clustering input |
| `cluster` | K-Means cluster number, 0-3 | Output; arbitrary ID |
| `cluster_name` | Descriptive physical-profile name | Output |
| `pca_x`, `pca_y` | First two PCA coordinates of prepared clustering features | Visualization coordinates |
| `tsne_x`, `tsne_y` | Two-dimensional t-SNE coordinates | Visualization coordinates; local geometry only |

## How to load it

This example downloads the labelled CSV from the Hugging Face dataset and plots the PCA coordinates. Set `x_col, y_col` to `tsne_x, tsne_y` to draw the t-SNE projection instead.

```python
from huggingface_hub import hf_hub_download
import matplotlib.pyplot as plt
import pandas as pd

csv_path = hf_hub_download(
    repo_id="iaac-maai/day3-team5-melbourne-housing-clustering",
    filename="data/melbourne_house_prices_with_clusters.csv",
    repo_type="dataset",
)
df = pd.read_csv(csv_path)
x_col, y_col = "pca_x", "pca_y"  # or "tsne_x", "tsne_y"
fig, ax = plt.subplots(figsize=(8, 6))
points = ax.scatter(df[x_col], df[y_col], c=df["cluster"], cmap="tab10", s=8, alpha=0.6)
ax.set(xlabel=x_col, ylabel=y_col, title="Melbourne housing clusters")
fig.colorbar(points, ax=ax, label="cluster ID")
plt.show()
```

## Method and quality

Numeric gaps are median-imputed; numeric inputs are standardized; `Type` is one-hot encoded; PCA retains at least 95% of feature variance. k was assessed from 2-8 with an elbow curve and silhouette on a fixed sample of up to 2,500 rows. K-Means and Ward achieved silhouettes of 0.22 and 0.17 respectively on the same 4,000-row sample; their ARI was 0.43. Five 80% subsample refits across seeds had ARI 0.97-0.98 against the full-data labels. This supports repeatability under that resampling design, not real-world validity.

## Limitations and biases

The source consists of historical records scraped from public Domain.com.au results, not a census of all Melbourne homes or transactions. It does not represent rentals, off-market properties, all suburbs or current market conditions, and coverage reflects what was listed and captured by that source between 2016 and 2018. Cleaning removed records with missing sale price or year-built information and omitted the highly incomplete `BuildingArea` field; those exclusions can create selection bias. Missing numeric clustering features are median-imputed, which pulls unknown values toward typical records and can hide meaningful differences, especially for land size. Standardization and PCA affect distances. K-Means at k=4 is one useful descriptive cut through overlapping property patterns; k=2 has the higher silhouette and four groups are not established natural categories. The t-SNE layout preserves local neighborhoods but not global distances. Historical price profiles are not current valuations.

## Related

- [GitHub course repository](https://github.com/iaac-maai/5-day3-assignment)
- [Day 3 notebook: unsupervised learning](https://github.com/iaac-maai/5-day3-assignment/blob/main/notebook/unsupervised_learning.ipynb)
- [Hugging Face model and model card](https://huggingface.co/iaac-maai/day3-team5-melbourne-housing-clustering)
- [Original Kaggle dataset](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market)

## Authors and licence

Prepared by Team 5: Breno, Diego, Sindhuja and Soumya, for the IAAC AI Methods course. The source and this adapted dataset are licensed CC BY-NC-SA 4.0, matching the Kaggle source. Credit Anthony Pino and the original dataset. Use is non-commercial and adaptations must use the same licence. This dataset contains historical records; it is not current pricing guidance.
