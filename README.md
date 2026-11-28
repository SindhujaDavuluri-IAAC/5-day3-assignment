# Day 3 - Melbourne housing typologies (Team 5)

Team members: Breno, Diego, Sindhuja and Soumya.

## Use case

A Melbourne home buyer, housing adviser or urban planner can use these exploratory groups to compare the physical forms and CBD accessibility represented in historical property sales. The costly mistake would be treating a cluster median as a current property valuation or purchase recommendation. The analysis is descriptive and does not estimate an individual home's market value.

## Dataset

We use Anthony Pino's [Melbourne Housing Market dataset on Kaggle](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market), originally scraped from publicly available Domain.com.au listings. Each row represents one historical property sale/listing record. The source contains 34,857 rows and 21 columns; the cleaned analysis data has 12,078 rows and 28 columns. The notebook downloads the original CSV through KaggleHub if it is not supplied locally.

The final cluster-labelled dataset is in [`dataset/melbourne_house_prices_with_clusters.csv`](dataset/melbourne_house_prices_with_clusters.csv) and published at [Hugging Face](https://huggingface.co/datasets/iaac-maai/day3-team5-melbourne-housing-clustering). The source dataset and adapted data release use **CC BY-NC-SA 4.0**: attribution, non-commercial use and ShareAlike terms apply. See the [dataset card](dataset/README.md).

## Repository structure

```text
notebook/
  data_cleaning_and_EDA.ipynb      # source loading, cleaning and EDA
  unsupervised_learning.ipynb      # cleaning plus clustering analysis and export
dataset/
  README.md                        # dataset card
  melbourne_house_prices_clean.csv # cleaned, unlabeled analysis data
  melbourne_house_prices_with_clusters.csv # required labeled dataset
figures/                           # generated EDA and clustering figures
models/
  README.md                        # Hugging Face model card
requirements.txt                   # pinned Python dependencies
LICENSE                            # MIT license for repository code
```

Raw data and serialized model files are excluded from this repository. The fitted pipeline is published on Hugging Face only.

## How to run

From the repository root, create an environment, install the pinned packages, then run either notebook:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

Open `notebook/data_cleaning_and_EDA.ipynb` to reproduce cleaning and EDA. Open `notebook/unsupervised_learning.ipynb` to reproduce the full cleaning and clustering analysis. If `data/melbourne_house_prices.csv` is absent, KaggleHub downloads the source. Kaggle credentials may be needed if anonymous download is unavailable. Outputs are saved under `dataset/` and `figures/`.

## Approach

We median-impute numeric inputs, standardize them, one-hot encode property type, reduce the prepared features with PCA retaining at least 95% of variance, then apply K-Means. Inputs are rooms, bedrooms, bathrooms, car spaces, land size, house age, distance to the CBD and property type. **Price is held out of preprocessing and clustering** and used only to describe the final groups. Latitude and longitude are also excluded from clustering; distance to the CBD captures a location measure without duplicating the map coordinates.

We choose a practical four-cluster cut using elbow and sampled silhouette diagnostics, compare K-Means with Ward on the same 4,000-row sample using silhouette and ARI, and check stability over five seeds and 80% subsamples. PCA and t-SNE coordinates are retained in the released dataset for visualization.

## Data quality

The cleaning notebook reduces the source from 34,857 rows and 21 columns to 12,078 rows and 28 engineered/retained columns. Records without a reported sale price are excluded from this historical-sales analysis, and `BuildingArea` is omitted because it is too incomplete. Average column missingness falls from 13.79% in the raw source to 0.87% after cleaning. Remaining numeric gaps are median-imputed only for clustering; the cleaned table retains its source-level missing values for transparency.

## Results

The data support four useful descriptive groups, although housing patterns overlap and form a continuum. On the fixed sample, k=4 has silhouette 0.22 (k=2: 0.26; k=3: 0.22; k=5: 0.22). Ward silhouette is 0.17 and its ARI against K-Means is 0.43 on the 4,000-sale comparison sample. Five 80% resampling runs have ARIs from 0.97 to 0.98 against the full-data reference, indicating high assignment consistency under this specific check.

| Cluster | Name | Sales | Defining physical profile | Median historical price (AUD) |
|---:|---|---:|---|---:|
| 0 | Outer-ring older spacious houses | 4,014 | 3 rooms; 586 m2 land; age 46; 13.4 km to CBD | $791,000 |
| 1 | Inner-ring older spacious houses | 2,143 | 3 rooms; 297 m2 land; age 107; 5.6 km to CBD | $1,269,000 |
| 2 | Outer-ring newer spacious houses | 3,203 | 4 rooms; 634 m2 land; age 37; 12.6 km to CBD | $1,250,000 |
| 3 | Inner-ring newer compact units | 2,718 | 2 rooms; 63 m2 land; age 32; 7.0 km to CBD | $590,000 |

The price column is a post-clustering profile, not an input or validation target. For the full profile and figure reading, see the [dataset card](dataset/README.md).

### k selection: elbow and silhouette

![K selection diagnostics](figures/23_k_selection_elbow_silhouette.png)

The inertia curve has no sharp elbow, and silhouette is highest at k=2 (0.26), versus 0.22 at k=4. We retain k=4 as a deliberate higher-detail summary for comparing several property profiles. It is one practical cut through a continuum, not the numerical winner or a claim of four natural types; if separation alone were the priority, k=2 would be preferred.

### PCA and t-SNE projections

![PCA and t-SNE views of the four clusters](figures/24_pca_and_tsne_clusters.png)

PCA shows broad overlap in linear projection; t-SNE shows local neighborhoods. t-SNE island spacing is not a global distance measure.

### Cluster sizes and post-hoc prices

![Cluster sizes and median historical sale prices](figures/25_cluster_sizes_and_price_profile.png)

Price differences are descriptive only. They do not validate the groups because price was intentionally excluded from clustering.

## Limitations

The records are historical, scraped sales/listings and do not represent current market prices. Missing numerical values are median-imputed; this can blur "unknown" with typical values, especially for land size. Standardization and PCA affect Euclidean distances. K-Means favors compact, roughly spherical clusters, Ward is only evaluated on a subset, and no external ground-truth labels exist. The stability check assesses seed/subsample consistency rather than real-world validity. t-SNE is a visualization aid with stochastic, local geometry. Cluster names summarize median patterns and should not be used as official dwelling categories or investment advice.

## AI usage disclosure

Generative AI assisted with code and documentation editing, explanations and comments. The team reviewed the analysis and is responsible for the data processing, figures and interpretation. No AI-generated description is presented as a verified property fact.

## Licence

Repository code is licensed under MIT (see [`LICENSE`](LICENSE)). The source data and adapted cluster-labelled dataset are released under CC BY-NC-SA 4.0, matching the Kaggle source's ShareAlike licence. The Hugging Face model card documents the model artifact's data-derived licence and intended use.
