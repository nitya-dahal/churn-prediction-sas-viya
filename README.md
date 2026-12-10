# Bank Customer Churn Prediction with Random Forest and Gradient Boosting (SAS Viya)

A predictive modelling project that identifies bank customers likely to leave, built in **SAS Viya for Learners** (Model Studio). This repository covers my part of a three-person group project for the module *Data Mining and Predictive Modelling (CT119-3-2-DMPM)*: the **Random Forest** and **Gradient Boosting** models, plus the shared exploratory analysis and pre-processing they build on.

**Author:** Nitya Dahal (TP088921)

| | Random Forest (RF-7) | Gradient Boosting (GB-7) |
|---|---|---|
| Validation accuracy (cutoff 0.2) | 78.48% | **78.81%** |
| AUC | **0.864** | 0.863 |
| F1 score | 0.7754 | **0.7803** |
| KS | **0.5810** | 0.5761 |
| Average squared error | 0.2188 | **0.2077** |

Gradient Boosting (GB-7) was the best model across all six algorithms the group built, and is the recommended model for deployment.

---

## Table of contents

1. [Project overview](#project-overview)
2. [Dataset](#dataset)
3. [Project settings](#project-settings)
4. [Exploratory data analysis and pre-processing](#exploratory-data-analysis-and-pre-processing)
5. [Random Forest](#random-forest)
6. [Gradient Boosting](#gradient-boosting)
7. [Results and comparison](#results-and-comparison)
8. [What drives churn](#what-drives-churn)
9. [How to rerun the pipeline in SAS Viya](#how-to-rerun-the-pipeline-in-sas-viya)
10. [Repository contents](#repository-contents)
11. [Limitations](#limitations)

---

## Project overview

Customer attrition is expensive for retail banks: winning a new customer costs far more than keeping an existing one. In this dataset 2,037 of 10,000 customers (20.4%) left the bank, but the bank does not know in advance who is at risk, so retention offers are either sent to everyone or arrive too late.

The goal is to build and compare classification models that predict the binary target `Exited` (1 = left, 0 = stayed), so that retention effort can be prioritised. The group followed the **Team Data Science Process (TDSP)**. Each member built, tuned, validated and interpreted two algorithms from different model families:

| Member | Algorithms |
|---|---|
| **Nitya Dahal (this repo)** | **Random Forest, Gradient Boosting** |
| Muhammad Sufyan Baig | Logistic Regression, Decision Tree |
| Wazir Ahmed | Neural Network, Support Vector Machine |

This README covers my two models in detail. The group-level comparison is only mentioned where it gives context.

## Dataset

The data is the **Bank Customer Churn Prediction** dataset (`Churn_Modelling.csv`) by Shantanu Dhakad on [Kaggle](https://www.kaggle.com/datasets/shantanudhakadd/bank-customer-churn-prediction). It was provided through the course and is used here for educational purposes only. The author does not state licence terms on the Kaggle page, so **the CSV is not redistributed in this repository**. Download it from Kaggle (or your course materials) to rerun the project.

- 10,000 customer records, 14 columns
- 10 input variables, 3 identifiers (`RowNumber`, `CustomerId`, `Surname`) and 1 target (`Exited`)
- Inputs: `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`
- No missing values; zero balances are genuine account states and were kept
- Class balance: 79.6% retained, 20.4% exited

## Project settings

All pipelines in the group project share the same project-level settings, so every model sees identical data and is compared fairly.

**Variable roles and measurement levels**

- `RowNumber`, `CustomerId` and `Surname` are given the **ID** role, so they are kept for reference but never used as predictors.
- `Exited` is the **binary target**, with event level **1** (customer left).
- `NumOfProducts` is set to **Nominal**, so each product count is its own category. This lets models capture the sharp, non-linear jump in churn at three and four products.

**Event-based sampling**

- Enabled with a **50% event proportion**.
- SAS keeps all 2,037 exited customers and randomly selects 2,037 retained customers, giving a balanced sample of **4,074 records**.
- This stops models trained on the 80/20 data from favouring the majority class and missing churners.

**Data partition**

- The balanced sample is split by **stratified partitioning** into **70% training** (2,852 records) and **30% validation** (1,222 records).
- Stratification keeps the 50/50 event ratio in both partitions, so the validation set holds **611 exited and 611 retained** customers.
- The training partition fits the models. The validation partition is used for tuning and model selection.

**Classification cutoff**

- Event-based sampling changes the class proportions, so SAS adjusts predicted probabilities back to the original churn rate of 20.4%.
- The default classification cutoff is therefore **overridden to 0.2** (roughly the original base rate) instead of 0.5. Any customer with an adjusted churn probability above 0.2 is classified as likely to exit.

**Model comparison (champion selection)**

- Class selection statistic: **Accuracy** at the 0.2 cutoff, on the validation partition.
- Supporting measures: F1, AUC, KS and average squared error, to confirm that higher accuracy reflects genuinely better separation of exited and retained customers.
- Selection depth 10 and ROC-based cutoff 0.20.

> Because the validation set is balanced (50% churners), a model with no skill scores about 50% accuracy, and the maximum possible cumulative lift is 2.0.

**Tuning approach**

Each algorithm has its own pipeline (`Data -> Transformations -> nine model nodes -> Model Comparison`). Every pipeline has the SAS default model plus **eight manually tuned experiments** (`-1` to `-8`). Autotuning was not used, so every setting was chosen by hand. Most experiments changed several hyperparameters at once to see how they interact.

## Exploratory data analysis and pre-processing

The shared EDA and pre-processing pipeline contains a Data Exploration node (EDA on the raw inputs), a Transformations node, a second Data Exploration node (to check the result), and two logistic regression models used to measure the effect of pre-processing.

<p align="center">
  <img src="docs/screenshots/eda-pipeline.png" width="700" alt="Group pipeline: Data Exploration, Transformations, and the two logistic regression models (LR Baseline and LR Preprocessed)"><br>
  <em>Group pipeline: Data Exploration, Transformations, and the two logistic regression models (LR Baseline and LR Preprocessed)</em>
</p>

**Findings that shaped the modelling**

- `Age`, `NumOfProducts`, `Balance`, `IsActiveMember` and `Geography` are the most informative inputs. `HasCrCard`, `Tenure`, `CreditScore` and `EstimatedSalary` add little.
- `Age` is the only clearly right-skewed input, with a long tail of older customers up to 92. Balance has a large spike at zero (36.2% of customers).
- Churn is non-linear: it rises steeply with age (7.5% for ages 18-30, 56.2% for ages 51-60) then falls for customers over 60.

<p align="center">
  <img src="docs/screenshots/eda-before-distributions.png" width="900" alt="Interval variable distributions before transformation: Age (left) and Balance (right)"><br>
  <em>Interval variable distributions before transformation: Age (left) and Balance (right)</em>
</p>

<p align="center">
  <img src="docs/screenshots/eda-before-normality.png" width="800" alt="Deviation from normality for the interval variables: Age sits furthest from zero skewness"><br>
  <em>Deviation from normality for the interval variables: Age sits furthest from zero skewness</em>
</p>

**Log transformation of Age**

The skewness-versus-kurtosis chart singled out `Age` as the main skewed input. A **log transformation** was applied in the Transformations node, creating `LOG_Age`. This compresses the long right tail and reduces the pull of older-customer outliers without removing any customers. On the full dataset it cuts skewness from 1.01 to 0.18. All other interval inputs were left unchanged because their skewness was already close to zero.

<p align="center">
  <img src="docs/screenshots/preprocess-log-age.png" width="700" alt="Log transformation of Age in the Transformations node"><br>
  <em>Log transformation of Age in the Transformations node</em>
</p>

<p align="center">
  <img src="docs/screenshots/eda-after-statistics.png" width="900" alt="Interval variable statistics after transformation: LOG_Age replaces Age as a model input"><br>
  <em>Interval variable statistics after transformation: LOG_Age replaces Age as a model input</em>
</p>

To measure the effect, two logistic regression models with identical settings were trained, one on the raw data and one after the Transformations node:

| Model | Accuracy | F1 | AUC | KS | ASE |
|---|---|---|---|---|---|
| LR Baseline | 76.43% | 0.764 | 0.841 | 0.540 | 0.220 |
| LR Preprocessed | 77.41% | 0.773 | 0.842 | 0.548 | 0.217 |

The pre-processed data improved every measure, so it was used as the input for all individual models. The final input set is ten variables: `LOG_Age`, `Balance`, `CreditScore`, `EstimatedSalary`, `Tenure` (interval), `Geography`, `NumOfProducts` (nominal), `Gender`, `HasCrCard` and `IsActiveMember` (binary).

## Random Forest

A Random Forest fits many decision trees on different samples of the data and different subsets of inputs, then combines their votes. The pipeline has the default model and eight experiments, all fed by the same transformed data.

<p align="center">
  <img src="docs/screenshots/rf-pipeline.png" width="900" alt="Random Forest pipeline: default model and eight tuning experiments feeding Model Comparison (RF-7 is the champion, marked with a star)"><br>
  <em>Random Forest pipeline: default model and eight tuning experiments feeding Model Comparison (RF-7 is the champion, marked with a star)</em>
</p>

**Tuning results**

<p align="center">
  <img src="docs/screenshots/rf-tuning-results.png" width="650" alt="Random Forest tuning results: validation accuracy, AUC and F1 for every run"><br>
  <em>Random Forest tuning results: validation accuracy, AUC and F1 for every run</em>
</p>

- Limiting depth to 10 (RF-1) did not help on its own, but adding a minimum leaf size of 10 (RF-2) raised accuracy to 78.40%.
- Shallow forests with large leaves (RF-4) underfitted, and Gini with 100 bins (RF-8) was weaker than information gain ratio.
- **RF-7** reached the highest validation accuracy (**78.48%**) along with the best AUC (0.8639) and KS (0.5810). Sampling only 3 inputs per split makes the trees less alike, and 300 trees average out the extra variance this creates.

**Champion configuration (RF-7)**

| Setting | Value |
|---|---|
| Number of trees | 300 |
| Class target voting method | Probability |
| Split criterion | Information gain ratio |
| Maximum depth | 10 |
| Minimum leaf size | 5 |
| Inputs sampled per split | 3 |
| In-bag sample fraction | 0.6 |
| Interval bins | 50 |
| Autotuning | Off |
| Seed | 12345 |

<p align="center">
  <img src="docs/screenshots/rf-node-properties.png" width="300" alt="Random Forest champion (RF-7): node properties"><br>
  <em>Random Forest champion (RF-7): node properties</em>
</p>

<p align="center">
  <img src="docs/screenshots/rf-error-plot.png" width="800" alt="Random Forest champion: error plot by number of trees"><br>
  <em>Random Forest champion: error plot by number of trees</em>
</p>

Validation error reaches its minimum of 0.153 at about 126 trees and then stays almost flat, so the extra trees add stability rather than accuracy. Training accuracy (82.22%) sits 3.7 points above validation accuracy (78.48%), which is typical for a forest of deep trees but shows some overfitting.

## Gradient Boosting

Gradient Boosting builds a sequence of shallow trees, each one correcting the errors of the previous ones. The pipeline mirrors the Random Forest one: a default model plus eight experiments.

<p align="center">
  <img src="docs/screenshots/gb-pipeline.png" width="900" alt="Gradient Boosting pipeline: default model and eight tuning experiments feeding Model Comparison (GB-7 is the champion, marked with a star)"><br>
  <em>Gradient Boosting pipeline: default model and eight tuning experiments feeding Model Comparison (GB-7 is the champion, marked with a star)</em>
</p>

**Tuning results**

<p align="center">
  <img src="docs/screenshots/gb-tuning-results.png" width="650" alt="Gradient Boosting tuning results: validation accuracy, AUC and F1 for every run"><br>
  <em>Gradient Boosting tuning results: validation accuracy, AUC and F1 for every run</em>
</p>

- A subsample rate of 0.8 (GB-1) gave the largest single early gain, from 77.25% to 78.23%.
- Deeper trees consistently hurt (GB-2 and GB-4), because deep trees overfit the training data.
- GB-8, a short and fast-learning model of 50 depth-3 trees, reached 78.40% and the highest AUC of the sequence (0.8651).
- **GB-7** reached the highest validation accuracy (**78.81%**) and the highest F1 score (**0.7803**), so it was retained as the final Gradient Boosting model.

**Champion configuration (GB-7)**

| Setting | Value |
|---|---|
| Number of trees | 200 (early stopping ended training at about 80) |
| Learning rate | 0.05 |
| Subsample rate | 0.6 |
| L1 / L2 regularisation | 0 / 1 |
| Maximum depth | 4 |
| Maximum branches | 2 |
| Minimum leaf size | 5 |
| Interval bins | 100 (quantile) |
| Early stopping | On (misclassification rate) |
| LightGBM | Off |
| Seed | 100 |

<p align="center">
  <img src="docs/screenshots/gb-node-properties-basic.png" width="300" alt="Gradient Boosting champion (GB-7): basic options"><br>
  <em>Gradient Boosting champion (GB-7): basic options</em>
</p>

<p align="center">
  <img src="docs/screenshots/gb-node-properties-tree-splitting.png" width="300" alt="Gradient Boosting champion (GB-7): tree-splitting options and early stopping"><br>
  <em>Gradient Boosting champion (GB-7): tree-splitting options and early stopping</em>
</p>

<p align="center">
  <img src="docs/screenshots/gb-error-plot.png" width="800" alt="Gradient Boosting champion: training and validation error by boosting iteration"><br>
  <em>Gradient Boosting champion: training and validation error by boosting iteration</em>
</p>

Early stopping ended training at about 80 trees, once validation error stopped improving. The training and validation curves stay close together. Training accuracy (80.50%) is only 1.7 points above validation accuracy (78.81%), so the low learning rate, subsampling and early stopping kept overfitting small.

## Results and comparison

Both champions were validated on the same held-out partition (1,222 customers, 611 exited and 611 retained) at the 0.2 cutoff.

| Metric | RF-7 | GB-7 |
|---|---|---|
| Accuracy | 0.7848 | **0.7881** |
| Average squared error | 0.2188 | **0.2077** |
| AUC | **0.8639** | 0.8627 |
| F1 score | 0.7754 | **0.7803** |
| Misclassification rate | 0.2152 | **0.2119** |
| Gini coefficient | **0.7278** | 0.7253 |
| KS | **0.5810** | 0.5761 |
| Cumulative lift (depth 10) | **1.9967** | 1.9804 |

| Confusion matrix measure | RF-7 | GB-7 |
|---|---|---|
| True positives (exits caught) | 454 | **460** |
| False negatives (exits missed) | 157 | **151** |
| False positives (retained flagged) | **106** | 108 |
| True negatives | **505** | 503 |
| Sensitivity (recall) | 74.3% | **75.3%** |
| Specificity | **82.7%** | 82.3% |
| Training accuracy | 82.22% | 80.50% |
| Validation accuracy | 78.48% | **78.81%** |

<p align="center">
  <img src="docs/screenshots/rf-gb-roc.png" width="700" alt="ROC curves for the Random Forest and Gradient Boosting champions (training and validation)"><br>
  <em>ROC curves for the Random Forest and Gradient Boosting champions (training and validation)</em>
</p>

**Reading the results**

- **Gradient Boosting is the stronger champion on the selection criterion.** It has higher accuracy, F1 and lower ASE, and misses six fewer churners at a cost of only two more false alarms.
- **Random Forest ranks customers slightly better.** It has the higher AUC, Gini and KS, and a top-decile lift of 1.9967 (the maximum possible here is 2.0).
- **Gradient Boosting generalises better.** Its train-to-validation gap is 1.7 points against 3.7 for the forest.
- Across the whole group, GB-7 was the overall champion. The top three models (Gradient Boosting, Neural Network and Random Forest) are within 0.33 percentage points of each other.

**Business meaning.** GB-7 catches 460 of 611 churners (75.3%), and about 81% of the customers it flags really are churners, so roughly four in five retention contacts would reach someone genuinely at risk. The 151 missed churners are the main remaining cost. Lowering the cutoff would catch more of them in exchange for more false alarms, a trade-off the bank should set according to the cost of its retention offer.

## What drives churn

Both ensembles agree on the top four drivers of churn: **age, number of products, balance and active membership**. These are the same four inputs the EDA flagged.

<p align="center">
  <img src="docs/screenshots/rf-variable-importance.png" width="900" alt="Random Forest champion: model variable importance"><br>
  <em>Random Forest champion: model variable importance</em>
</p>

<p align="center">
  <img src="docs/screenshots/gb-variable-importance.png" width="900" alt="Gradient Boosting champion: variable importance"><br>
  <em>Gradient Boosting champion: variable importance</em>
</p>

- Random Forest spreads importance more evenly (`CreditScore` and `EstimatedSalary` get about 0.15 each), because sampling only 3 inputs per split forces weaker variables into some trees.
- Gradient Boosting concentrates on the strong signals and gives those two inputs about 0.09.
- `HasCrCard` is the least important variable in both models, which confirms the EDA finding that credit card ownership has almost no relationship with churn.

The highest-risk customers are those aged roughly 41-60, with three or more products, inactive members, and customers in Germany.

## How to rerun the pipeline in SAS Viya

SAS Viya projects cannot be exported as plain code, so rerunning means rebuilding the pipelines in **Model Studio** using the settings above. You need a SAS Viya for Learners account.

1. **Get the data.** Download `Churn_Modelling.csv` from Kaggle or your course materials.
2. **Create a project.** In SAS Viya, open **Build Models** (Model Studio), create a new project of type *Data Mining and Machine Learning*, and import the CSV as the data source.
3. **Set variable roles.** Set `RowNumber`, `CustomerId` and `Surname` to **ID**. Set `Exited` to the **target** and `NumOfProducts` to **Nominal**.
4. **Set project settings.**
   - *Event-Based Sampling:* enable it with a 50% event proportion.
   - *Partition Data:* use stratified partitioning with 70% training and 30% validation.
   - *Rules (Model Comparison):* class selection statistic **Accuracy**, selection depth 10, ROC-based cutoff 0.20, and tick **Override the default classification cutoff** with a value of **0.2**.
5. **Build the shared pipeline.** Add a **Transformations** node and apply a log transformation to `Age` (this creates `LOG_Age`). Optionally add Data Exploration nodes before and after it to reproduce the EDA.
6. **Build the Random Forest pipeline.** Connect Random Forest nodes to the Transformations node, one default and eight experiments, and add a **Model Comparison** node. Reproduce RF-7 with 300 trees, probability voting, information gain ratio, depth 10, leaf size 5, 3 inputs per split, in-bag fraction 0.6, 50 bins, autotuning off and seed 12345.
7. **Build the Gradient Boosting pipeline.** Do the same with Gradient Boosting nodes. Reproduce GB-7 with 200 trees, learning rate 0.05, subsample 0.6, L1 = 0, L2 = 1, depth 4, 2 branches, leaf size 5, 100 quantile bins, early stopping on (misclassification rate), LightGBM off and seed 100.
8. **Run and compare.** Run each pipeline. The Model Comparison node picks the champion by validation accuracy at the 0.2 cutoff. The tuning experiments are listed in the tuning-results screenshots above.

Results may differ slightly from those reported if the sampling or partition seeds differ.

## Repository contents

```
.
├── README.md
└── docs/
    └── screenshots/      Pipeline, node-property, error-plot, ROC, variable-importance and EDA screenshots
```

No `.sas` code is included, because the SAS Viya export does not contain code and all modelling was configured through the Model Studio interface.

## Limitations

- **Balanced validation set.** Accuracy, F1 and lift are measured on a 50/50 sample. They are not directly comparable with performance on the real 80/20 customer base, which is why the 0.2 cutoff is applied.
- **Small differences between models.** The top models differ by under half a percentage point, so the ranking could change with a different random split.
- **Manual tuning.** Only eight experiments per algorithm were run, with several settings changed at once, so the champion is a good configuration rather than a proven optimum.
- **No external test set.** Tuning and selection both used the validation partition.
- **Single dataset, no deployment.** The project evaluates predictive performance only. Any real improvement in retention would need separate testing of the actions taken.

## Acknowledgements

Group project by Group Z (Wazir Ahmed, Nitya Dahal, Muhammad Sufyan Baig) under the supervision of Dr. Preethi Subramanian. Dataset by Shantanu Dhakad (Kaggle, 2021).
