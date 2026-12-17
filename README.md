# Breast cancer tumour classification from scratch

Four classifiers written in NumPy, without scikit-learn, that predict whether a breast tumour is
benign or malignant: logistic regression, a linear support vector machine (SVM), k-nearest
neighbours (KNN) and a decision tree. They are trained and compared on the
[Wisconsin Diagnostic Breast Cancer dataset](https://doi.org/10.24432/C5DW2B)
(569 tumours, 30 features).

This is a learning project and not a medical tool.

## Results

Scores on 113 held-out tumours, 46 of them malignant. Hyperparameters were chosen by 5-fold
cross-validation on the other 456.

| Model               | Accuracy | Precision | Recall | F1    | Missed cancers |
| ------------------- | -------- | --------- | ------ | ----- | -------------- |
| SVM                 | 97.3%    | 97.8%     | 95.7%  | 96.7% | 2 of 46        |
| Logistic regression | 96.5%    | 97.7%     | 93.5%  | 95.6% | 3 of 46        |
| KNN                 | 94.7%    | 97.6%     | 89.1%  | 93.2% | 5 of 46        |
| Decision tree       | 90.3%    | 88.9%     | 87.0%  | 87.9% | 6 of 46        |

![Confusion matrices for the four models](results/figures/confusion_matrices.png)

- **Recall matters most here**, because a missed cancer is worse than a false alarm. The SVM
  misses the fewest, but it beats logistic regression by a single patient. A test set this small
  cannot settle which of the two is better.
- **Two malignant tumours are missed by all four models**, so agreement between the models does
  not make a "benign" prediction safe.

### Why these scores are lower than in the first version

The original coursework picked hyperparameters by their accuracy on the test set and then reported
that same accuracy (98.2% for the SVM). That makes scores look better than they would be on new
patients. Tuning now uses only the training data. KNN changed the most: its missed cancers went from
2 to 5. The original numbers can still be reproduced with the second command below.

## Run it

Needs Python 3.12 or newer. The data is included in the repository.

```bash
git clone https://github.com/Xaviemille/Model-to-predict-Benign-or-Malignant-from-scratch.git
cd Model-to-predict-Benign-or-Malignant-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_experiment.py                     # tune, train, evaluate (about 5 minutes)
python run_experiment.py --tuning test-set   # reproduce the original coursework numbers
python -m pytest                             # run the tests
```

## What is where

```
breast_cancer/
  data.py               load, split and standardise the data
  models/               the four classifiers, one file each
  metrics.py            accuracy, precision, recall and F1
  tuning.py             search spaces and grid search
run_experiment.py       runs the whole pipeline
notebooks/
  01_data_exploration   distributions, outliers and correlations
  02_model_evaluation   results, errors and feature use
results/                scores, chosen hyperparameters and figures
tests/                  checks on the data, metrics and models
data/                   the dataset and its description
```

## Method

1. Shuffle with a fixed seed and hold out 20% of the rows as the test set.
2. Standardise every feature using the training mean and standard deviation.
3. For each model, try every hyperparameter combination (145 in total) with stratified 5-fold
   cross-validation and keep the most accurate. Scaling is refitted inside each fold.
4. Retrain on the full training set and score once on the test set.

| Model               | How it is implemented                                  | Combinations |
| ------------------- | ------------------------------------------------------ | ------------ |
| Logistic regression | batch gradient descent, cross-entropy loss, L2 penalty | 48           |
| SVM                 | sub-gradient descent on the hinge loss, linear kernel  | 36           |
| KNN                 | brute-force search, Euclidean or Manhattan distance    | 16           |
| Decision tree       | greedy splits by information gain (entropy)            | 45           |

## Limitations

- One test set of 113 tumours: each tumour is worth 0.9 percentage points of accuracy.
- Hyperparameters are chosen by accuracy, although recall is the metric that matters most.
- The SVM and logistic regression only draw linear boundaries.
- All the data comes from one source, so performance on other patients is unknown.

## Credits

The original Jupyter notebook was written by Kamille Nguefo Kowo and Ramona Jha as a group project
for PHYS4035 (Machine Learning in Science, Part 1) at the University of Nottingham.

Kamille later reworked it into this repository. The was split
into modules, hyperparameter tuning was moved from the test set to cross-validation, and tests and
documentation were added.

The model code was adapted from tutorials credited at the top of each file in `breast_cancer/models/`.
The dataset is by Wolberg, Mangasarian, Street and Street, CC BY 4.0.
