# Report Milestone 3

**Team:** H&Z. **Members:** EL FADILI Hajar (Kaggle: elfadiliHajar, GitHub: elfdlH), OUFKIR Zineb (Kaggle: llkaszineb-Oufkir, GitHub: LLkaszineb-Oufkir).
**Final submission:** `submission_m2_v3.csv`, **public score: 0.44275**, private score: pending.

## 1. The Problem

For each of the 19,919 test ads of a Moroccan used-car marketplace, we predict the probability that the car sells within 30 days. Each ad has a table row, a French title and description, and up to 4 photos. The training set has 30,000 ads.

The metric is the **log loss**: it rewards well-calibrated probabilities and heavily penalises confident mistakes. A constant prediction of the sale rate scores about **0.672**.

## 2. What We Found in the Data

- **Moderate imbalance:** 39.7% of the ads are sold, so we did not resample.
- **Missing values** (training set):
  - Colour: 9,681, model: 7,718, price: 6,790, make: 3,849, mileage: 3,772.
- **Price:** it has very large values and the two classes overlap strongly, so price alone separates them poorly.
- **Leakage:** `buyer_rating` exists only after a sale (sale rate 100% when present, 21% when missing). We removed it, since it is unknown when the ad is posted.
- **Hidden information:** many missing prices and mileages are written in the ad text.

## 3. Validation

The provided baseline is a Linear Discriminant Analysis (LDA) trained on complete rows only (37.8% of the data). It gives the sale rate to the 12,341 incomplete test ads. Its cross-validation score (0.6217) is computed on complete rows and cannot be compared with ours.

From Milestone 1 version 3 onwards, we used a 5-fold **StratifiedGroupKFold on `seller_id`**:

- Each fold keeps the same sale rate.
- All ads of a seller stay in the same fold, so the model is evaluated on sellers it has not seen.
- This is conservative: about 40% of the test ads come from sellers who also appear in the training set.

The same folds are used for every base model and for LightGBM. The first two versions used an ungrouped 5-fold cross-validation.

## 4. Milestone 1: Tabular Data

We replaced the baseline with **LightGBM**, which handles missing values and keeps all the training rows.

- **v1:** 15 columns, one-hot encoding, 200 trees.
  - CV: 0.5947
  - Public: 0.59602
- **v2:** added car age, price per km and number of options, with 500 trees and a lower learning rate.
  - CV: 0.5948
  - No improvement (not submitted).
- **v3:** all tabular columns, native categorical features, price and mileage relative to similar cars, seller features, early stopping and 3 seeds.
  - CV: 0.5498
  - Public: 0.54679

Several things changed between v2 and v3, so the improvement cannot be attributed to a single one.

## 5. Milestone 2: Text and Images

### 5.1. First Attempt: Concatenation (v1, CV 0.5264)

We put 50 SVD components of TF-IDF and 512 ResNet18 image values directly into LightGBM. The many weak dimensions did not use the signal well, and the information hidden in the text was not recovered.

### 5.2. Stacking and Text Extraction (v2, CV 0.4559)

- **Text extraction:** regular expressions recovered 11,317 of the 11,392 missing prices and 2,223 of the 6,206 missing mileages (training and test data together). Missing makes and models were also searched for in the text.
- **Stacking:** the text (word and character TF-IDF) and the images (ResNet18) are each summarised by a logistic regression. Its **out-of-fold (OOF) prediction** becomes one LightGBM feature, so no training ad is scored by a model that learned its label.
- We added 16 PCA components of the images and compared raw, Platt and isotonic calibration.

| Features (cumulative) | CV Log Loss | Gain |
|---|---:|---:|
| Tabular | 0.5358 | — |
| + Text | 0.4873 | 0.0485 |
| + Images | 0.4568 | 0.0305 |

**Observations:**

- Text is the most valuable addition.
- Images are weak alone (about 0.649), but still help the combined model.

### 5.3. Final Model (v3, CV 0.4536, Public 0.44275)

The final model combines three sources of information in **LightGBM (3 seeds × 5 folds)**:

- **Tabular data:** table features, values recovered from the text, market and seller features.
- **Text:** the OOF text model and neighbour features.
- **Images:** the OOF image model, PCA and neighbour features.

Additional techniques:

- **Neighbour features:** for each ad, we look at its 20 most similar ads (cosine similarity on text and on images) among the training folds, and use their sale rate and similarity.
- We tested a linear model on text and binned tabular variables (CV 0.4864 alone). It was largely redundant with the tree model.
- Three LightGBM settings were compared. The deeper one (`num_leaves=31`, `reg_lambda=10`) was best, and the two best settings are blended.
- **Calibration:** Platt scaling and clipping to [0.005, 0.995] are applied at the end.

## 6. Results

| Version | CV Log Loss | Public Score |
|---|---:|---:|
| M1 v1: LightGBM, one-hot | 0.5947 | 0.59602 |
| M1 v2: Manual features | 0.5948 | Not submitted |
| M1 v3: Market and seller features | 0.5498 | 0.54679 |
| M2 v1: Concatenated text and images | 0.5264 | — |
| M2 v2: Stacking and text extraction | 0.4559 | — |
| **M2 v3: Final model** | **0.4536** | **0.44275** |

The public score improved by **0.104** from the Milestone 1 final model to the Milestone 2 final model, and we reached our target of a score below **0.45**.

## 7. What We Learned

1. The way each modality is represented matters: compact out-of-fold predictions worked much better than hundreds of raw columns.
2. The text carries information that the table lacks, including prices and mileages.
3. A validation strategy that matches the real situation (new sellers, no information from after the sale) is essential.
4. More features do not automatically help, as Milestone 1 version 2 showed.

## 8. Limitations and Future Work

- The same out-of-fold predictions were used for early stopping and to choose features, settings, blend weight and calibration. The CV score is therefore slightly optimistic; nested cross-validation would fix this.
- The last improvement (0.4559 to 0.4536) is small and should be confirmed with several fold splits.
- Feature statistics and the TF-IDF vocabulary use train and test inputs together (never the test labels). In production, future ads would not be available.
- The extraction rules miss formats such as `150k km`.

**Possible next steps:**

- A pretrained French or multilingual text encoder.
- Stronger image encoders.
- Tests that change one component at a time.

## 9. Reproducibility and Resources

From a fresh clone of the repository, with the Kaggle access configured:

```bash
just setup
just data
uv run python -m kit.extract_image_features
uv run python -m kit.train_m2_v3
just check submissions/submission_m2_v3.csv
```

The image embeddings are not stored in the repository, so the extraction step is required (several hours on a CPU). Random seeds are fixed and package versions are locked in `uv.lock`; small numerical differences remain possible.

**Resources:**

- scikit-learn
- LightGBM
- PyTorch and torchvision (ResNet18 pretrained on ImageNet)

**No external dataset was used.**