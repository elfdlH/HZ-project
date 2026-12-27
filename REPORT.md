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

---

## 1. The Problem

For each of 19,919 test ads, we predict the probability that the car sells within 30 days. Each ad has a table row, a French title and description, and up to 4 photos.

The training set has 30,000 ads.

The metric is **Log Loss**, which measures how accurately the predicted probabilities match the actual outcomes.

It rewards well-calibrated probabilities and heavily penalises confident mistakes.  

A constant prediction of the sale rate scores about **0.672**.

---

## 2. What We Found in the Data

- **Moderate imbalance:** 39.7% of the ads are sold, so we did not resample.
- **Missing values:** In the training set:
  - Colour: 9,681 missing values.
  - Model: 7,718.
  - Price: 6,790.
  - Make: 3,849.
  - Mileage: 3,772.
- **Price:** It has very large values and the two classes overlap strongly, so price alone separates them poorly.
- **Leakage:** `buyer_rating` exists only after a sale (sale rate 100% when present, 21% when missing). We removed it.
- **Hidden information:** Many missing prices and mileages are written in the ad text.

---

## 3. Validation

The provided baseline is a Linear Discriminant Analysis (LDA) trained on complete rows only (37.8% of the data). It gives the sale rate to the 12,341 incomplete test ads.

Its cross-validation score (0.6217) is computed on complete rows and cannot be compared with ours.

From Milestone 1 version 3 onwards, we used a 5-fold **StratifiedGroupKFold on `seller_id`**:

- Each fold keeps the same sale rate.
- All ads of a seller stay in the same fold.
- The model is therefore evaluated on sellers it has not seen.

The same folds are used for every base model and for LightGBM.

The first two versions used an ungrouped 5-fold cross-validation.

---

## 4. Milestone 1: Tabular Data

We replaced the baseline with **LightGBM**, which handles missing values and keeps all the training rows.

### Versions

- **v1:** 15 columns, one-hot encoding, 200 trees.
  - CV: 0.5947
  - Public: 0.59602

- **v2:** Added car age, price per km and number of options, with 500 trees and a lower learning rate.
  - CV: 0.5948
  - No improvement.

- **v3:** All tabular columns, native categorical features, price and mileage relative to similar cars, seller features, early stopping and 3 seeds.
  - CV: 0.5498
  - Public: 0.54679

Several things changed between v2 and v3, so the improvement cannot be attributed to a single one.

---

## 5. Milestone 2: Text and Images

### 5.1. First Attempt: Concatenation (v1, CV 0.5264)

We put 50 SVD components of TF-IDF and 512 ResNet18 image values directly into LightGBM.

The many weak dimensions did not use the signal well, and the information hidden in the text was not recovered.

### 5.2. Stacking and Text Extraction (v2, CV 0.4559)

Several improvements were introduced:

- **Text extraction:** Regular expressions recovered:
  - 11,317 of the 11,392 missing prices.
  - 2,223 of the 6,206 missing mileages.
  - These figures cover training and test data together.

- Missing makes and models were also searched for in the text.

- **Stacking:** The text (word and character TF-IDF) and images are each summarised by a logistic regression.

  Its **out-of-fold (OOF) prediction** becomes one LightGBM feature, so no training ad is scored by a model that learned its label.

- We added 16 PCA components of the images and compared raw, Platt and isotonic calibration.

### Cumulative Feature Results

| Features (cumulative) | CV Log Loss | Gain |
|---|---:|---:|
| Tabular | 0.5358 | — |
| + Text | 0.4873 | 0.0485 |
| + Images | 0.4568 | 0.0305 |

**Observations:**

- Text is the most valuable addition.
- Images are weak alone (about 0.649), but still help the combined model.

### 5.3. Final Model (v3, CV 0.4536, Public 0.44275)

The final architecture combines three main sources of information:

**1. Tabular data**
- Table features.
- Text extraction.
- Market and seller features.

**2. Text**
- Title and description.
- TF-IDF models.
- Neighbour features.

**3. Images**
- ResNet18.
- PCA.
- Logistic regression.
- Neighbour features.

These features are combined using **LightGBM (3 seeds × 5 folds)**, followed by blending, calibration and clipping.

#### Additional Techniques

- **Neighbour features:** For each ad, we look at its 20 most similar ads (cosine similarity on text and on images) among the training folds, and use their sale rate and similarity.

- We also tested a linear model on text and binned tabular variables (CV 0.4864 alone). It was largely redundant with the tree model.

- Three LightGBM settings were compared. The deeper one (`num_leaves=31`, `reg_lambda=10`) was best, and the two best settings are blended.

- **Calibration:** Platt scaling and clipping to [0.005, 0.995] are applied at the end.

---

## 6. Results

| Version | CV Log Loss | Public Score |
|---|---:|---:|
| M1 v1: LightGBM, one-hot | 0.5947 | 0.59602 |
| M1 v2: Manual features | 0.5948 | Not submitted |
| M1 v3: Market and seller features | 0.5498 | 0.54679 |
| M2 v1: Concatenated text and images | 0.5264 | — |
| M2 v2: Stacking and text extraction | 0.4559 | — |
| **M2 v3: Final model** | **0.4536** | **0.44275** |

The public score improved by **0.104** from the Milestone 1 final model to the Milestone 2 final model.

We also reached our target of a score below **0.45**.

---

## 7. What We Learned

1. The way each modality is represented matters: compact out-of-fold predictions worked much better than hundreds of raw columns.

2. The text carries information that the table lacks, including prices and mileages.

3. A validation strategy that matches the real situation (new sellers, no information from after the sale) is essential.

4. More features do not automatically help, as Milestone 1 version 2 showed.

---

## 8. Limitations and Future Work

- The same out-of-fold predictions were used for early stopping and to choose features, settings, blend weight and calibration. Therefore, the CV score is slightly optimistic. Nested cross-validation would fix this.

- The last improvement (0.4559 to 0.4536) is small and should be confirmed with several fold splits.

- Feature statistics and the TF-IDF vocabulary use train and test inputs together (never the test labels). In production, future ads would not be available.

- The extraction rules miss formats such as `150k km`.

### Possible Next Steps

- A pretrained French or multilingual text encoder.
- Stronger image encoders.
- Tests that change one component at a time.

---

## 9. Reproducibility and Resources

From a fresh clone of the repository, with the Kaggle access configured:

```bash
just setup
just data
uv run python -m kit.extract_image_features
uv run python -m kit.train_m2_v3
just check submissions/submission_m2_v3.csv
```

The image embeddings are not stored in the repository, so the extraction step is required. It can take a few hours on a CPU.

Random seeds are fixed and package versions are locked in `uv.lock`; small numerical differences remain possible.

### Resources

- scikit-learn
- LightGBM
- PyTorch
- torchvision (ResNet18 pretrained on ImageNet)

**No external dataset was used.**
