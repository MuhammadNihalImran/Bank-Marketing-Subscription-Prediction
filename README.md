# Bank-Marketing-Subscription-Prediction

## Project Overview

This is a university Machine Learning assignment based on the UCI Bank Marketing dataset. The goal of the project is to predict whether a bank customer will subscribe to a term deposit (`yes` or `no`) using supervised binary classification.

The repository includes the full implementation and analysis in `ML_CCP_Assignment.ipynb`, along with the accompanying assignment report in `ML_CCP_Report.pdf`.

## Objectives

- Load and explore the UCI Bank Marketing dataset to understand feature distributions, missing values, and class imbalance.
- Apply a structured preprocessing pipeline (missing value handling, outlier clipping, encoding, and scaling) without data leakage.
- Train and compare individual classifiers and ensemble methods using Stratified 5-Fold Cross-Validation.
- Analyze overfitting using training vs. cross-validation accuracy and evaluate complexity control through pruning and regularization.
- Evaluate models on a held-out test set using Accuracy, Precision, Recall, F1-score, and confusion matrices, and select the most effective model for identifying potential subscribers.

## Dataset Information

- **Dataset:** UCI Bank Marketing Dataset (fetched via `ucimlrepo` using dataset ID `222`)
- **Total Records:** 45,211
- **Original Columns:** 17 (7 numerical `int64` columns and 10 categorical `object` columns, including the target)
- **Target Variable:** `y` (`no` or `yes`)
- **Class Distribution (Imbalanced):**
  - `no`: 39,922 records (88.3%)
  - `yes`: 5,289 records (11.7%)
- **Train/Test Split:** After dropping `duration` (leaving 15 input features before encoding), the dataset is split 80/20 using stratified sampling (`random_state=42`), resulting in 36,168 training records and 9,043 test records (7,985 `No` and 1,058 `Yes`).

## Technologies and Libraries Used

- Python
- `ucimlrepo` (fetching the UCI Bank Marketing dataset)
- `pandas` (data loading, cleaning, encoding, and tabular analysis)
- `matplotlib` and `seaborn` (exploratory plots, metric comparison charts, and confusion matrix visualizations)
- `scikit-learn` (train/test splitting, scaling, feature selection, classification models, cross-validation, and evaluation metrics)
- Jupyter Notebook / Google Colab

## Data Preprocessing

All preprocessing transformations are fitted on the training set and applied to the test set:

1. **Column Removal:** Dropped the `duration` column before splitting the data into features (`X`) and target (`y`).
2. **Stratified Split:** Split the dataset into 80% training and 20% testing sets with `stratify=y` and `random_state=42`.
3. **Missing Value Handling:**
   - `job` (288 missing) and `education` (1,857 missing) were imputed with the mode of the training set.
   - `contact` (13,020 missing) and `poutcome` (36,959 missing) were filled with the category `"Missing"`.
4. **Outlier Treatment:** Applied 1st and 99th percentile clipping (computed on the training set) to the numerical columns (`age`, `balance`, `day_of_week`, `campaign`, `pdays`, `previous`).
5. **Categorical Encoding:** Applied one-hot encoding (`pd.get_dummies(..., drop_first=True)`) and aligned training and test columns.
6. **Feature Scaling:** Standardized the numerical columns using `StandardScaler`.
7. **Target Encoding:** Encoded the target variable `y` (`no` -> `0`, `yes` -> `1`) using `LabelEncoder`.
8. **Feature Selection Inspection:** Used `SelectKBest` (`f_classif`, `k=15`) to inspect the top 15 features (`balance`, `campaign`, `pdays`, `previous`, `job_blue-collar`, `job_retired`, `job_student`, `housing_yes`, `contact_cellular`, `month_dec`, `month_mar`, `month_may`, `month_oct`, `month_sep`, `poutcome_success`). The models themselves were trained and evaluated on the full preprocessed feature set (`X_train` and `X_test`).

## Machine Learning Models

Five core classification models were trained and evaluated on the test set:

1. **Decision Tree** (`DecisionTreeClassifier` with `class_weight="balanced"`)
2. **Naive Bayes** (`GaussianNB`)
3. **Support Vector Machine (SVM)** (`SVC` with RBF kernel, `C=1.0`, and `class_weight="balanced"`)
4. **Bagging Classifier** (`BaggingClassifier` with balanced `DecisionTreeClassifier`, `n_estimators=100`, `max_samples=0.8`)
5. **AdaBoost Classifier** (`AdaBoostClassifier` with balanced depth-1 `DecisionTreeClassifier`, `n_estimators=100`, `learning_rate=0.5`)

In addition, a **Pruned Decision Tree** (`max_depth=8`, `min_samples_leaf=5`) and a **Regularized SVM** (`C=0.1`) were evaluated during cross-validation to study overfitting and train-validation accuracy gaps.

## Model Evaluation Results

Models were assessed using Stratified 5-Fold Cross-Validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), overfitting comparison (training accuracy vs. cross-validation accuracy), and final evaluation on the 9,043 held-out test records.

### Test Set Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Decision Tree | 0.8394 | 0.3046 | 0.2902 | 0.2972 |
| Naive Bayes | 0.8591 | 0.4015 | 0.4159 | 0.4085 |
| SVM | 0.8221 | 0.3513 | 0.6153 | 0.4473 |
| Bagging | 0.8912 | 0.5916 | 0.2259 | 0.3269 |
| Boosting | 0.8932 | 0.6503 | 0.1881 | 0.2918 |

### Key Observations

- **Final Model Selection:** **SVM** was selected as the best overall model based on achieving the highest **Recall (0.6153 / 61.53%)** and **F1-score (0.4473)** on the test set, which is important for detecting potential subscribers in an imbalanced dataset.
- **Accuracy vs. Recall Trade-off:** Boosting achieved the highest test Accuracy (`0.8932`) and Precision (`0.6503`), while Bagging achieved `0.8912` Accuracy and `0.5916` Precision, but both ensemble models had lower Recall (`0.1881` and `0.2259`).
- **Overfitting Analysis:** Comparing training accuracy against 5-fold cross-validation accuracy showed notable overfitting in the unpruned Decision Tree (1.0000 train vs. 0.8367 CV) and Bagging (0.9963 train vs. 0.8908 CV). Naive Bayes, SVM, and Boosting showed small gaps between training and cross-validation accuracy.

## Visualizations and Confusion Matrices

All visualizations are generated and saved directly inside `ML_CCP_Assignment.ipynb`, including:

- Histograms and boxplots of numerical features for outlier and distribution inspection
- Count plots comparing categorical features against term deposit subscription (`y`)
- Bar charts comparing cross-validation metrics and test set metrics across models
- Confusion matrices (`ConfusionMatrixDisplay` with `No` and `Yes` labels) for SVM on training data, all five models on training data, and all five models on the test set

## How to Run the Notebook

1. Clone the repository:

   ```bash
   git clone https://github.com/MuhammadNihalImran/Bank-Marketing-Subscription-Prediction.git
   cd Bank-Marketing-Subscription-Prediction
   ```

2. Install the required Python libraries:

   ```bash
   pip install ucimlrepo pandas matplotlib seaborn scikit-learn
   ```

3. Open `ML_CCP_Assignment.ipynb` in Jupyter Notebook, VS Code, or Google Colab and run the cells sequentially. Note that an internet connection is required in Step 2 to download the dataset via `ucimlrepo` (which also exports `bank_marketing.csv` to the working directory).

## Project Structure

```text
Bank-Marketing-Subscription-Prediction/
├── ML_CCP_Assignment.ipynb   # Complete implementation, EDA, modeling, and evaluation
├── ML_CCP_Report.pdf         # Assignment report
└── README.md                 # Project documentation
```

## Conclusion

Because the Bank Marketing dataset is imbalanced (88.3% `no` vs. 11.7% `yes`), Accuracy alone is not sufficient for selecting the best classifier. While Boosting and Bagging achieved higher overall Accuracy and Precision, they missed many positive subscription cases. **SVM** achieved the highest Recall (61.53%) and F1-score (0.4473) on the test set, making it the best choice for identifying potential term deposit subscribers. The complete implementation and analysis can be found in `ML_CCP_Assignment.ipynb`.
