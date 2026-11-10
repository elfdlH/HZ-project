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

**What did not work (in one line each):**
*   Manual feature engineering (v2) did not improve the score compared to the raw LightGBM (v1).
*   The multimodal approach (Text + Image Stacking) was tested internally but discarded because it was too complex to explain in a 2-page report, with a minimal score gain compared to v3.

## 3. Resources used
*   **Scikit-learn** (Pipelines, cross-validation, OneHotEncoder) - https://scikit-learn.org/
*   **LightGBM** (Gradient Boosting model) - https://lightgbm.readthedocs.io/
*   **No external pretrained models or external data** were used. We strictly followed the competition rules.

## 4. How to reproduce the final submission
From a fresh clone of the GitHub repository:
1. Place the data files in the `data/` folder.
2. Run the exact command: 
   `uv run python -m kit.train_m1_v3`
3. The script generates the file `submissions/submission_m1_v3.csv`.

*Execution time: About 1 to 2 minutes on a standard CPU (no GPU needed).*