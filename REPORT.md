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

Final report: see [FINAL_REPORT.md](FINAL_REPORT.md)