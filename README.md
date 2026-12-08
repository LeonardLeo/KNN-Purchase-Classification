# K-Nearest Neighbours (KNN)

Customer purchase classification using the ten nearest observations in the feature space. Age and estimated salary are standardised so that salary does not dominate the distance calculation.

## Data and evaluation

The `Social_Network_Ads.csv` dataset contains 400 observations, split into 300 training and 100 test records. The target is `Purchased` (0 or 1).

K-nearest neighbours with `n_neighbors=10`.

The script reports accuracy, error rate, class-0 precision and recall, and ten-fold cross-validation accuracy. Training and test decision regions are plotted with Matplotlib.

## Usage

```bash
python -m pip install numpy pandas matplotlib scikit-learn
cd "knn"
python "KNN.py"
```

*June 2022 | Machine learning fundamentals. The historical code standardises features before the split, so its evaluation is exploratory rather than an independent performance estimate.*
