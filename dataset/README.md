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
---

# Melbourne Housing Market - cluster-labelled dataset

A cleaned, exploratory clustering of Melbourne housing sales derived from Anthony Pino's [Melbourne Housing Market on Kaggle](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market). The source data were scraped from publicly available Domain.com.au listings. Each row is one historical sale record. The CSV has 12,078 rows and preserves the cleaned source columns while adding K-Means labels and visualization coordinates.

## The clusters

K-Means with k=4 was fit to standardized physical/property features and distance to the CBD. Sale price was excluded from the clustering inputs and used only for the post-hoc price profile below. Cluster numbers are arbitrary.

| Number | Name | Size | Defining features (medians) | Figure reading |
|---:|---|---:|---|---|
| 0 | Outer-ring older spacious houses | 4,014 | House; 3 rooms; 586 m2 land; 46 years old; 13.4 km from CBD | In the PCA/t-SNE figure this is a broad house group; its overlap with other house groups means boundaries are approximate. Median historical price: AUD 791,000. |
| 1 | Inner-ring older spacious houses | 2,143 | House; 3 rooms; 297 m2 land; 107 years old; 5.6 km from CBD | Appears as an older, closer-in house profile; PCA shows broad overlap rather than a sharply isolated island. Median historical price: AUD 1,269,000. |
| 2 | Outer-ring newer spacious houses | 3,203 | House; 4 rooms; 634 m2 land; 37 years old; 12.6 km from CBD | Larger, relatively newer houses; t-SNE emphasizes local neighborhoods and should not be read as global distance. Median historical price: AUD 1,250,000. |
| 3 | Inner-ring newer compact units | 2,718 | Unit; 2 rooms; 63 m2 land; 32 years old; 7.0 km from CBD | Compact units form a distinct physical profile; their t-SNE position indicates local similarity only. Median historical price: AUD 590,000. |

These groups summarize a continuum, not a validated taxonomy. Prices are historical medians and are not used as model inputs or evidence that the groups are objectively "premium" or "affordable."

### Figures

![K selection diagnostics](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering/resolve/main/figures/23_k_selection_elbow_silhouette.png)

The inertia curve has no sharp elbow, and silhouette favors k=2 (0.26) over k=4 (0.22). We retain k=4 as a deliberate higher-detail summary for comparing several physical-property profiles. It is one practical cut through overlapping data, not the numerical winner or a claim of four natural types; if separation alone were the priority, k=2 would be preferred.

![PCA and t-SNE cluster projections](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering/resolve/main/figures/24_pca_and_tsne_clusters.png)

PCA displays broad overlap; t-SNE emphasizes local neighborhoods. Neither projection supplies external validation.

## Columns

The CSV includes the cleaned Kaggle fields and engineered cleaning features. The columns below are the main inputs and required outputs; the remaining cleaned source/engineered columns (for example `Suburb`, `Address`, `Date`, `CouncilArea`, `Latitude`, `Longitude`, `Regionname`, `SaleYear`, and `SaleMonth`) are preserved for context and EDA.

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

## Method and quality

Numeric gaps are median-imputed; numerical inputs are standardized; `Type` is one-hot encoded; PCA retains at least 95% of feature variance. k was assessed from 2-8 with an elbow curve and a silhouette score on a fixed sample of up to 2,500 rows. K-Means and Ward achieved silhouettes of 0.22 and 0.17 respectively on the same 4,000-row sample; their ARI was 0.43. Five 80% subsample refits across seeds had ARI 0.97-0.98 against the full-data labels. The result is stable under this resampling design but this does not prove real-world validity.

## Related

- [GitHub course repository](https://github.com/iaac-maai/5-day3-assignment)
- [Day 3 notebook: unsupervised learning](https://github.com/iaac-maai/5-day3-assignment/blob/main/notebook/unsupervised_learning.ipynb)
- [Hugging Face model and model card](https://huggingface.co/iaac-maai/day3-team5-melbourne-housing-clustering)
- [Original Kaggle dataset](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market)

## Authors and licence

Prepared by Team 5: Breno, Diego, Sindhuja and Soumya, for the IAAC AI Methods course. The source and this adapted dataset are licensed CC BY-NC-SA 4.0, matching the Kaggle source. Credit Anthony Pino and the original dataset. Use is non-commercial and adaptations must use the same licence. This dataset contains historical records; it is not current pricing guidance.
