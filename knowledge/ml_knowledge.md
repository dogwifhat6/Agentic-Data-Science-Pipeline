# ML Knowledge Base
# Static, authoritative reference for the ML researcher agent.
# Sections are retrieved SELECTIVELY based on EDA findings and problem type.
# Format: ## SECTION: <section_name>

## SECTION: tabular_classification

### Beginner (start here)
- **LogisticRegression** (sklearn): Always the baseline for binary/multiclass. Fast,
  interpretable. Use `max_iter=1000` to avoid convergence warnings. Check coefficients
  for feature importance.
- **DecisionTreeClassifier**: Easy to interpret (plot the tree). Prone to overfitting
  — always set `max_depth` (3-8 for small datasets).
- **KNeighborsClassifier**: Simple, no training phase. Works well for small datasets
  with clear clusters. Sensitive to feature scale — ALWAYS normalize first.

### Intermediate
- **RandomForestClassifier**: Ensemble of trees, much less overfitting than a single
  tree. Set `n_estimators=100-300`, use `class_weight='balanced'` for imbalanced data.
  Feature importances via `.feature_importances_`.
- **GradientBoostingClassifier** (sklearn): Sequential boosting, often beats RF on
  tabular data. Slower to train. Key params: `n_estimators`, `learning_rate` (0.01-0.1),
  `max_depth` (3-5).
- **SVM (SVC)**: Strong on small-to-medium datasets. Use `kernel='rbf'` for nonlinear
  boundaries. MUST scale features first (StandardScaler). Slow on >10k rows.

### Advanced
- **XGBoost (XGBClassifier)**: State-of-the-art for tabular. Handles missing values
  natively. Use `use_label_encoder=False, eval_metric='logloss'`. Key params:
  `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`.
- **LightGBM (LGBMClassifier)**: Faster than XGBoost on large datasets. Use
  `is_unbalance=True` for imbalanced data. Handles categoricals natively with
  `categorical_feature` parameter.
- **CatBoost (CatBoostClassifier)**: Best for datasets with many categoricals. Use
  `cat_features` parameter. Needs no encoding. `verbose=0` to suppress output.

### When to use what
- <1k rows: LogisticRegression, KNN, SVM
- 1k-50k rows: RandomForest, GradientBoosting, XGBoost
- >50k rows: LightGBM, XGBoost (with GPU if available)
- Many categoricals: CatBoost or LightGBM
- Need interpretability: LogisticRegression, DecisionTree, or SHAP on any model

---

## SECTION: tabular_regression

### Beginner (start here)
- **LinearRegression**: Always the baseline. Check R² and residual plots. If R² < 0.3,
  the features may not predict the target well.
- **Ridge / Lasso** (sklearn): Regularized linear models. Ridge (L2) when all features
  matter; Lasso (L1) for automatic feature selection (drives coefficients to zero).
  Use `RidgeCV` / `LassoCV` for built-in alpha tuning.
- **DecisionTreeRegressor**: Non-linear, but overfits easily. Set `max_depth`.

### Intermediate
- **RandomForestRegressor**: Robust, handles nonlinearity. `n_estimators=100-300`.
  Feature importances included.
- **GradientBoostingRegressor**: Often the best single sklearn model for regression.
  Tune `learning_rate` and `n_estimators` together (lower LR = more estimators).
- **ElasticNet**: Combines L1 + L2 penalties. Good when features are correlated.

### Advanced
- **XGBRegressor**: Same advantages as classification version. Use
  `objective='reg:squarederror'`.
- **LGBMRegressor**: Fast on large data. `objective='regression'`.
- **SVR**: For small datasets with complex patterns. Scale features first.

### Metrics (CRITICAL — never use classification metrics for regression)
- **RMSE** (Root Mean Squared Error): Most common. Penalizes large errors.
- **MAE** (Mean Absolute Error): More robust to outliers than RMSE.
- **R²** (R-squared): Proportion of variance explained. 1.0 = perfect. Can be negative.
- **MAPE**: Percentage error. Useful for business interpretation but breaks on zero values.
- NEVER use accuracy, F1, precision, recall, or classification_report for regression.
- If you log-transform the target, INVERSE-TRANSFORM predictions before computing metrics
  (report in original units, not log units).

---

## SECTION: imbalanced_data

### The Problem
When one class dominates (e.g., 95% negative, 5% positive), a naive model achieves
high accuracy by always predicting the majority class. This is misleading — the model
has learned NOTHING about the minority class.

### Detection
- `value_counts()` on the target column. Imbalance ratio < 0.3 is concerning.
- If the minority class has <100 samples, expect fragile models.

### Beginner Fixes
- **class_weight='balanced'**: Tell the model to penalize minority-class errors more.
  Supported by LogisticRegression, RandomForest, SVM, and most sklearn classifiers.
- **Stratified split**: Always use `stratify=y` in `train_test_split` to preserve
  class proportions in train and test sets.

### Intermediate Fixes
- **SMOTE** (imblearn): Synthetic oversampling of the minority class. Apply ONLY to
  training data, NEVER to test data. `from imblearn.over_sampling import SMOTE`.
- **Threshold tuning**: After training, adjust the decision threshold (default 0.5)
  using precision-recall curves. Lowering it catches more positives at the cost of
  more false positives.

### Advanced Fixes
- **Cost-sensitive learning**: Set `scale_pos_weight` in XGBoost, `is_unbalance` in
  LightGBM.
- **Ensemble methods**: BalancedRandomForest, EasyEnsemble (imblearn).
- **Focal loss**: For extreme imbalance in neural networks.

### Evaluation (CRITICAL)
- **DO NOT** report only accuracy — it's meaningless for imbalanced data.
- Use **F1-score** (harmonic mean of precision and recall) on the MINORITY class.
- Use **PR-AUC** (Precision-Recall Area Under Curve) — better than ROC-AUC for
  imbalanced data because ROC-AUC is insensitive to class proportions.
- Report the full **classification_report** showing per-class precision/recall/F1.
- **Confusion matrix**: Always inspect it. A model with 95% accuracy but 0% recall
  on the minority class is useless.

---

## SECTION: feature_engineering_preprocessing

### Categorical Encoding
- **One-hot encoding** (`pd.get_dummies`): For low-cardinality categoricals (<10-15
  unique values). Creates one column per category.
- **Label encoding** (`LabelEncoder`): For ordinal categoricals (e.g., low/medium/high).
  Use with tree-based models only — linear models interpret it as numeric order.
- **Target encoding**: For high-cardinality categoricals. Replace each category with
  the mean of the target. Use with cross-validation to avoid leakage.
- **Drop high-cardinality IDs**: Columns like customer_id, transaction_id, phone_number
  are identifiers, NOT features. Always drop them.

### Numerical Preprocessing
- **StandardScaler**: Zero mean, unit variance. Required for SVM, KNN, LogisticRegression,
  PCA. Not needed for tree-based models.
- **MinMaxScaler**: Scales to [0, 1]. Use when features must be non-negative.
- **Log transform**: For heavily right-skewed features. `np.log1p(x)` (handles zeros).
  If you log-transform the TARGET, you MUST `np.expm1()` predictions back to original
  scale before reporting metrics.
- **RobustScaler**: Uses median/IQR instead of mean/std. Better with outliers.

### Missing Data
- **Drop columns** with >50% missing — they're more noise than signal.
- **Impute** with median (numerical) or mode (categorical). Use `SimpleImputer`.
- **Indicator columns**: `df['col_missing'] = df['col'].isna().astype(int)` can capture
  whether missingness itself is informative.
- NEVER impute AFTER splitting — fit the imputer on train, transform on test (to avoid
  data leakage).

### Feature Selection
- **Correlation filter**: Drop one of any pair with |correlation| > 0.95 (redundant).
- **Variance threshold**: Drop constant or near-constant features.
- **Feature importance**: From RandomForest or XGBoost `.feature_importances_`.
- **Recursive Feature Elimination** (sklearn RFE): Iteratively remove weakest features.

### Common Pitfalls
- Data leakage: Never fit scalers/encoders/imputers on the FULL dataset. Always
  fit on train, then transform test separately.
- Target leakage: A feature that contains information from the future or is derived
  from the target (e.g., "churned_last_month" predicting "churn").
- Encoding boolean columns: Convert Yes/No, True/False to 1/0 BEFORE get_dummies.

---

## SECTION: evaluation_metrics

### Classification
| Metric | When to use | Formula |
|--------|------------|---------|
| **Accuracy** | Balanced classes ONLY | correct / total |
| **Precision** | Cost of false positives is high (spam detection) | TP / (TP + FP) |
| **Recall** | Cost of false negatives is high (disease detection) | TP / (TP + FN) |
| **F1-score** | Imbalanced classes, need balance of P and R | 2·P·R / (P + R) |
| **ROC-AUC** | Ranking ability, threshold-independent | Area under ROC curve |
| **PR-AUC** | Imbalanced data (preferred over ROC-AUC) | Area under PR curve |

### Regression
| Metric | When to use | Notes |
|--------|------------|-------|
| **RMSE** | General purpose, penalizes large errors | sqrt(mean(errors²)) |
| **MAE** | Robust to outliers | mean(|errors|) |
| **R²** | Proportion of variance explained | 1 = perfect, can be negative |
| **MAPE** | Business-friendly percentage | Breaks when target has zeros |

### Cross-validation
- Always use **k-fold cross-validation** (k=5 or k=10) for model comparison.
- Use **StratifiedKFold** for classification (preserves class proportions).
- Report mean ± std of the metric across folds.
- Final evaluation on the held-out TEST set (never used during training or CV).

### Model Comparison Protocol
1. Train all candidate models with default hyperparameters.
2. Compare using cross-validated scores on the TRAINING set.
3. Select the best 1-2 models for hyperparameter tuning.
4. Tune with RandomizedSearchCV or GridSearchCV (cv=3-5, use the right scoring metric).
5. Evaluate the final tuned model on the TEST set. Report this as the final score.

---

## SECTION: hyperparameter_tuning

### Methods (beginner → advanced)
- **Manual tuning**: Change one param at a time, observe the effect. Fine for learning
  but slow and incomplete.
- **GridSearchCV**: Exhaustive search over a param grid. Use for small grids (<100
  combinations). Expensive for large grids.
- **RandomizedSearchCV**: Samples random combinations from param distributions. Almost
  always preferred over GridSearchCV — better coverage for the same compute budget.
  Use `n_iter=20-50`, `cv=3-5`.
- **Bayesian optimization** (optuna, hyperopt): Learns from past evaluations to focus
  on promising regions. Best for expensive models or large search spaces.

### Common Param Grids (sklearn)

**RandomForestClassifier/Regressor**:
```python
param_dist = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [None, 5, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'class_weight': ['balanced', None],  # classification only
}
```

**GradientBoostingClassifier/Regressor**:
```python
param_dist = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth': [3, 4, 5, 6],
    'subsample': [0.8, 0.9, 1.0],
}
```

**XGBClassifier/Regressor**:
```python
param_dist = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [3, 5, 7, 9],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'reg_alpha': [0, 0.1, 1],
    'reg_lambda': [1, 2, 5],
}
```

### Tips
- Always set `random_state` for reproducibility.
- Use the CORRECT scoring metric in `scoring=` (not accuracy for imbalanced data).
- Set `n_jobs=-1` to parallelize across CPU cores.
- After tuning, retrain on the FULL training set with the best params, then evaluate
  on the test set ONE time.

---

## SECTION: clustering_unsupervised

### Algorithms
- **KMeans**: Fast, assumes spherical clusters of similar size. Choose k with the
  elbow method or silhouette score. Scale features first.
- **DBSCAN**: Finds arbitrarily shaped clusters, detects outliers. Key params: `eps`
  (neighborhood radius) and `min_samples`. No need to specify k.
- **Agglomerative Clustering**: Hierarchical. Use dendrograms to choose k. Good for
  small-medium datasets.
- **Gaussian Mixture Models (GMM)**: Soft clustering (probabilities, not hard labels).
  Choose n_components with BIC/AIC.

### Evaluation (no ground truth)
- **Silhouette score**: -1 to 1. Higher = better-defined clusters. >0.5 is good.
- **Calinski-Harabasz index**: Higher = better. Ratio of between/within cluster variance.
- **Elbow method**: Plot inertia vs k. The "elbow" is the optimal k.
- **Davies-Bouldin index**: Lower = better. Measures cluster separation.

### Preprocessing (CRITICAL for clustering)
- ALWAYS scale features (StandardScaler) — distance-based methods are scale-sensitive.
- Remove or encode categoricals before clustering.
- Consider PCA for dimensionality reduction before clustering (>10 features).

---

## SECTION: time_series

### Key Concepts
- **Stationarity**: Most models assume the series is stationary (constant mean/variance).
  Test with ADF test (`adfuller`). Differencing to achieve stationarity.
- **Trend vs Seasonality**: Decompose with `seasonal_decompose` to visualize.
- **Train/test split**: NEVER shuffle time series data. Split chronologically.

### Models (beginner → advanced)
- **ARIMA**: Classic. Auto-tune with `auto_arima` (pmdarima). Good for univariate
  non-seasonal data.
- **SARIMA**: ARIMA + seasonality. Use when clear seasonal patterns exist.
- **Prophet** (Facebook): Easy to use, handles holidays and seasonality automatically.
  Good baseline.
- **XGBoost with lag features**: Create features like `lag_1`, `lag_7`, `rolling_mean_7`.
  Often beats ARIMA on tabular time series.
- **LSTM / GRU**: Deep learning for complex patterns. Need lots of data (>10k points).

### Metrics
- **MAE, RMSE**: Standard. Same as regression.
- **MAPE**: Percentage error, business-friendly.
- **SMAPE**: Symmetric MAPE, handles near-zero values better.

---

## SECTION: text_nlp

### Preprocessing
- Lowercasing, removing punctuation/numbers.
- **Tokenization**: Split text into words/subwords.
- **Stop word removal**: Remove common words (the, is, a).
- **Stemming / Lemmatization**: Reduce words to root form.

### Feature Extraction
- **TF-IDF** (TfidfVectorizer): Weighted bag of words. Good baseline for classification.
  Set `max_features=5000-10000`, `ngram_range=(1,2)`.
- **Word2Vec / GloVe**: Pre-trained word embeddings. Average across words for document
  representation.
- **Sentence-BERT**: Pre-trained sentence embeddings. State-of-the-art for similarity.

### Models
- **Naive Bayes** (MultinomialNB): Fast baseline for text classification with TF-IDF.
- **LogisticRegression + TF-IDF**: Often surprisingly strong.
- **Fine-tuned BERT / DistilBERT**: State-of-the-art. Use HuggingFace transformers.
  Needs GPU for practical training times.

---

## SECTION: image_vision

### Approaches
- **Traditional**: Extract features (HOG, SIFT, color histograms) → sklearn classifier.
  Works for simple tasks.
- **Transfer learning** (recommended): Use a pre-trained CNN (ResNet, EfficientNet,
  VGG) as a feature extractor or fine-tune it. `torchvision.models` or `keras.applications`.
- **From scratch**: Only if you have >50k labeled images and specific domain needs.

### Data Augmentation
- Random rotation, flipping, cropping, color jitter.
- `torchvision.transforms` or `keras.preprocessing.image.ImageDataGenerator`.
- Augment ONLY training data, never test data.

### Metrics
- Same as classification (accuracy for balanced, F1 for imbalanced).
- Top-k accuracy for multi-class with many classes.

---

## SECTION: audio

### Preprocessing
- **Spectrogram / Mel spectrogram**: Convert audio waveform to 2D image-like
  representation. Use `librosa.feature.melspectrogram`.
- **MFCC** (Mel-frequency cepstral coefficients): Compact audio features. Standard
  for speech tasks.
- **Chroma features**: For music-related tasks.

### Models
- Treat spectrograms as images → use CNNs (transfer learning works).
- **SVM + MFCC**: Simple baseline for audio classification.
- **wav2vec2 / HuBERT**: Pre-trained models for speech tasks. HuggingFace.
