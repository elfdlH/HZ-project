# Report Milestone 1

**Team:** H&Z. **Members:** EL FADILI Hajar (Kaggle: elfadiliHajar, GitHub: elfdlH), OUFKIR Zineb (Kaggle: llkaszineb-Oufkir, GitHub: LLkaszineb-Oufkir).
**Final submission:** submission_m1_v3.csv, **public score: 0.54679**, private score: pending.

## 1. What we found in the data
We explored the tabular data using our `M1_exploration.ipynb` notebook and found several key points:
*   **Class Imbalance:** The dataset (30,000 ads) is imbalanced, with approximately 40% of sales (`sold_30d = 1`) and 60% of non-sales.
*   **Target Leakage:** The `buyer_rating` column is only filled for cars that were already sold. When the rating is present, the sale rate is 100%, compared to 21% when it is missing. We excluded it from the model to prevent the algorithm from "cheating".
*   **Missing Data:** Many numerical (price, mileage) and categorical (color, model) variables contain missing values (NaN).
*   **Outliers:** The `price_mad` variable contains extreme outliers, which can mislead simple linear models.
*   **Text and Images:** Although this is a multimodal problem, the instructor indicated that a score < 0.6 is achievable without these modalities. We focused on tabular data for this milestone.

## 2. What we built
We built several pipelines using **LightGBM**. Unlike the baseline LDA (which drops incomplete rows), LightGBM handles missing values natively, allowing us to keep 100% of the training data.

*   **Version 1 (v1):** Simple pipeline with LightGBM and a `OneHotEncoder` for categorical variables.
    *   *Validation (5-fold CV):* 0.5947 | *Kaggle Public Score:* 0.59602.
*   **Version 2 (v2):** Added manual *Feature Engineering* (car age, price per km, total options).
    *   *Validation (5-fold CV):* 0.5948. *Lesson learned:* LightGBM was already capturing these underlying relationships, so manual feature engineering did not improve the score. We did not submit this version to Kaggle.
*   **Version 3 (v3 - Final):** Used LightGBM's native categorical features (no OneHotEncoding). Added market-relative features (e.g., price ratio compared to the median price of cars with the same model/year). We used *Early Stopping* and a `StratifiedGroupKFold` validation based on `seller_id` to avoid data leakage. Predictions were averaged over 3 different seeds for stability.
    *   *Validation (GroupKFold):* 0.5498.
    *   *Kaggle Public Score:* **0.54679**.

## 3. Resources used
*   **Scikit-learn** (Pipelines, cross-validation, OneHotEncoder) - https://scikit-learn.org/
*   **LightGBM** (Gradient Boosting model) - https://lightgbm.readthedocs.io/
*   **No external pretrained models or external data** were used. We strictly followed the competition rules.

## 4. How to reproduce the final submission
From a fresh clone of the GitHub repository:
1. Download the competition data into the `data/` folder by running: 
   `just data`
2. Run the exact command to train the final model and generate the predictions:
   `uv run python -m kit.train_m1_v3`
3. The script automatically creates the file `submissions/submission_m1_v3.csv`, which can be uploaded to Kaggle.

# Report Milestone 2

**Team:** H&Z. **Members:** EL FADILI Hajar (Kaggle: elfadiliHajar, GitHub: elfdlH), OUFKIR Zineb (Kaggle: llkaszineb-Oufkir, GitHub: LLkaszineb-Oufkir).
**Final submission:** submission_m2_v3.csv, **public score: 0.44275**, private score: pending.

## 1. What we found in the data
Building on our Milestone 1, we explored the multimodal nature of the data (tabular, text, and images) and found several critical points:
*   **Massive Missing Data:** We found 11,392 missing prices and 6,206 missing mileages in the tabular data. However, these values are often explicitly written in the ad's text description.
*   **Text as the Main Signal:** Text descriptions and titles (in French/Darija) contain strong keywords that significantly impact the sale probability. 
*   **Images are weak alone:** Passing the 512 image embeddings (ResNet18) directly into a Gradient Boosting model (as done in v1) creates noise and overfitting.
*   **Redundancy in Linear Models:** A purely linear model on text (TF-IDF) and binned tabular data is highly informative (CV 0.4864 alone) but becomes redundant when combined with tree-based models if not handled carefully.
*   **Data Leakage & Grouping:** Confirmed that `buyer_rating` is a post-sale leak. We also validated using `StratifiedGroupKFold` on `seller_id` to ensure the model generalizes to new sellers.

## 2. What we built
We built a multimodal machine learning pipeline using **LightGBM**, **Scikit-learn**, **PyTorch (ResNet18)**, and **Regex**. We iterated through three distinct versions to optimize the Binary Log Loss.

*   **Version 1 (v1): Naive Concatenation.**
    *   *Method:* We extracted TF-IDF features (reduced to 50 dimensions via SVD) and merged the 512 ResNet18 image embeddings directly with the tabular data into LightGBM.
    *   *Validation (5-fold CV):* 0.5264.
    *   *Lesson learned:* The model "drowned" in the high-dimensional image embeddings. Additionally, missing values were not properly handled.

*   **Version 2 (v2): Stacking OOF & Regex Extraction.**
    *   *Method:* **The breakthrough.** We used Regex to recover 11,317 hidden prices and 2,223 hidden mileages from the text. Instead of naive concatenation, we trained Out-Of-Fold (OOF) Logistic Regressions on the text and images, feeding their predictions (`txt_lr` and `img_lr`) as single, powerful features to LightGBM. We also added PCA on images and used Platt Scaling for calibration.
    *   *Validation (GroupKFold):* 0.4559.
    *   *Ablation:* Tabular (0.5358) + Text (0.4873) + Images (0.4568). *This proved the text was the most valuable modality.*

*   **Version 3 (v3 - Final): kNN Features & LightGBM Tuning.**
    *   *Method:* We added k-Nearest Neighbors (kNN) features (e.g., "the sale rate of the 20 most similar ads") based on text and image similarity. We also extended our hyperparameter grid and found that a "deeper" LightGBM (`num_leaves=31`, `reg_lambda=10`) worked best. Calibration was optimized using Platt scaling and a clip of `[0.005, 0.995]`.
    *   *Validation (GroupKFold):* 0.4536.
    *   *Kaggle Public Score:* **0.44275** (Successfully achieved the < 0.45 objective).

## 3. Resources used
*   **Scikit-learn** (Pipelines, Logistic Regression, PCA, SVD) - https://scikit-learn.org/
*   **LightGBM** (Gradient Boosting model) - https://lightgbm.readthedocs.io/
*   **PyTorch & Torchvision** (Pre-trained ResNet18 for image embeddings) - https://pytorch.org/
*   **No external data** was used. We strictly followed the competition rules (no `buyer_rating`, no external datasets).

## 4. How to reproduce the final submission
From a fresh clone of the GitHub repository:
1. Download the competition data into the `data/` folder by running:
   `just data`
2. Extract the image features (this may take a few hours on a CPU, we recommend using the pre-generated `image_embeddings.csv` file):
   `uv run python -m kit.extract_image_features`
3. Run the exact command to train the final model and generate the predictions:
   `uv run python -m kit.train_m2_v3`
4. The script automatically creates the file `submissions/submission_m2_v3.csv`, which can be uploaded to Kaggle.

--- 

# Report Milestone 3

*Team:* H&Z. *Members:* EL FADILI Hajar (Kaggle: elfadiliHajar, GitHub: elfdlH), OUFKIR Zineb (Kaggle: llkaszineb-Oufkir, GitHub: LLkaszineb-Oufkir).
*Final submission:* submission_m2_v3.csv, *public score: 0.44275*, private score: pending.

## 1. The problem

For each of the 19,919 test ads of a Moroccan used-car marketplace, we predict the probability that the car sells within 30 days. Each ad has a table row, a French title and description, and up to 4 photos; the training set has 30,000 ads. The metric is the *log loss*: it rewards well-calibrated probabilities and heavily penalises confident mistakes. Predicting the sale rate (39.7%) for every ad scores about 0.672.

## 2. What we found in the data

- *Missing values* (train): colour 9,681, model 7,718, price 6,790, make 3,849, mileage 3,772. Many missing prices and mileages are written in the ad text.
- *Leakage:* buyer_rating exists only after a sale (sale rate 100% when present, 21% when missing). We removed it: it is unknown when the ad is posted.
- *Price* has very large values and the two classes overlap strongly, so price alone separates them poorly.
- The classes are moderately imbalanced (39.7% sold); we did not resample.

## 3. Validation

The provided baseline (LDA on complete rows only, 37.8% of the data) gives the sale rate to the 12,341 incomplete test ads. Its CV score (0.6217) is computed on complete rows and cannot be compared with ours.

From Milestone 1 v3 onwards we use a 5-fold *StratifiedGroupKFold on seller_id*: the sale rate is the same in each fold and all ads of a seller stay together, so the model is evaluated on unseen sellers. This is conservative, since about 40% of the test ads come from sellers who also appear in the training set. The same folds are used for every base model and for LightGBM. The first two versions used an ungrouped 5-fold CV.

## 4. Milestone 1: tabular data

We replaced the baseline with *LightGBM*, which handles missing values natively and keeps every training row.

- *v1:* 15 columns, one-hot encoding, 200 trees. CV 0.5947, public 0.59602.
- *v2:* added car age, price per km and number of options, 500 trees. CV 0.5948: no gain (not submitted).
- *v3:* all columns, native categorical features, price and mileage relative to similar cars, seller features, early stopping, 3 seeds. CV 0.5498, public 0.54679. Several things changed between v2 and v3, so the gain cannot be attributed to a single one.

## 5. Milestone 2: text and images

*v1, concatenation (CV 0.5264).* We put 50 SVD components of TF-IDF and the 512 ResNet18 values directly into LightGBM. The many weak dimensions drowned the signal, and the information hidden in the text was not recovered.

*v2, extraction and stacking (CV 0.4559).*
- Text extraction: regular expressions recovered 11,317 of the 11,392 missing prices and 2,223 of the 6,206 missing mileages (train and test together). Missing makes and models were searched in the text using the values known in the data.
- Stacking: the text (word and character TF-IDF) and the images (ResNet18) are each summarised by a logistic regression. Its *out-of-fold prediction* becomes one LightGBM feature, so no training ad is scored by a model that saw its label. We also added 16 PCA components of the images.
- Ablation (cumulative CV): tabular 0.5358, + text 0.4873, + images 0.4568. Text is the most valuable modality; images are weak alone (about 0.649) but still help the combined model.

*v3, final (CV 0.4536, public 0.44275).* We added *neighbour features*: for each ad, the sale rate and similarity of its 20 most similar ads among the training folds (cosine similarity on text and on images). Three LightGBM settings were compared; the deeper one (num_leaves=31, reg_lambda=10) was best and the two best are blended (3 seeds × 5 folds). Platt scaling and a clip to [0.005, 0.995] are applied at the end. A linear model on text and binned tabular variables (CV 0.4864 alone) was largely redundant with the trees.

## 6. Results

| Version | CV log loss | Public score |
|---|---:|---:|
| Baseline LDA (provided kit) | not comparable | 0.65001 |
| M1 v1: LightGBM, one-hot | 0.5947 | 0.59602 |
| M1 v2: manual features | 0.5948 | not submitted |
| M1 v3: market and seller features | 0.5498 | 0.54679 |
| M2 v1: concatenated text and images | 0.5264 | not submitted |
| M2 v2: extraction and stacking | 0.4559 | not submitted |
| *M2 v3: final model* | *0.4536* | *0.44275* |

The public score improved by 0.104 between the final models of Milestones 1 and 2, and we reached the target of 0.45.

## 7. What we learned

1. The representation of each modality matters: a few out-of-fold predictions work much better than hundreds of raw columns.
2. The text holds information the table lacks, including prices and mileages.
3. The validation must match the real situation (new sellers, nothing known after the sale).
4. More features do not automatically help (M1 v2); changing one component at a time makes the results readable.

## 8. Limitations and next steps

- The same out-of-fold predictions served for early stopping and for choosing features, settings, blend weight and calibration, so the CV is slightly optimistic. Nested cross-validation would fix this. The last gain (0.4559 to 0.4536) is small and should be confirmed on several fold splits.
- Feature statistics and the TF-IDF vocabulary use train and test inputs together (never the test labels); in production, future ads would not be available.
- Our extraction rules miss formats such as 150k km.
- Next: a pretrained French or multilingual text encoder, stronger image encoders, and one-change-at-a-time tests.

## 9. Reproducibility and resources

From a fresh clone, with Kaggle access configured:

bash
just setup
just data
uv run python -m kit.extract_image_features
uv run python -m kit.train_m2_v3
just check submissions/submission_m2_v3.csv


The image embeddings are not stored in the repository, so the extraction step is required (several hours on a CPU). Seeds are fixed and package versions are pinned in uv.lock; small numerical differences remain possible.

*Resources:* scikit-learn, LightGBM, PyTorch and torchvision (ResNet18 pretrained on ImageNet). No external dataset was used, and buyer_rating was not used.
