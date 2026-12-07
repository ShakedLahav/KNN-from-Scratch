"""
Starter template – KNN assignment (numpy only)
Dataset: city_neighborhoods_knn_seed20251216.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def train_val_test_split(X, y, train=0.6, val=0.2, test=0.2, seed=123):
    """Split arrays into train/val/test using a fixed RNG seed."""
    assert abs(train + val + test - 1.0) < 1e-9
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_train = int(round(train * n))
    n_val = int(round(val * n))
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx]


def zscore_fit(X_train):
    """Calculate the mean and standard deviation of the training features."""
    mu = np.sum(X_train, axis = 0) / len(X_train)
    sigma = np.sqrt(np.sum((X_train - mu) ** 2, axis=0) / len(X_train))
    sigma[sigma == 0] =1 
    return mu, sigma


def zscore_transform(X, mu, sigma):
    """Apply Z-Score normalization using training statistics."""
    z = (X - mu) / sigma
    return z


def distance(a, B, ord = 2):
    """Calculate Minkowski distances from a sample to all rows in B."""
    ocld = (np.sum((abs(a-B)) ** ord, axis =1 ))** (1/ord)
    return ocld


def knn_predict(X_train, y_train, X_query, k):
    """Predict class labels using KNN and resolve ties by the smallest label."""
    results = []
    for query in X_query:
        dis = distance(query,X_train)
        dis_sort_index = np.argsort(dis)
        kn = dis_sort_index[:k]
        kn_class = y_train [kn]
        uni,count = np.unique(kn_class, return_counts = True)
        max_index = np.argmax(count)
        result = uni[max_index]
        results.append (result)
    return np.array(results)


def accuracy(y_true, y_pred):
    """Calculate the proportion of correctly classified samples."""
    correct = y_pred == y_true 
    pre =  np.sum(correct)/ len(y_true)
    return pre


def select_k_by_validation(val_acc, ks, tolerance=0.005):
    """Select the smallest K within the allowed tolerance of the best validation accuracy."""
    maxi_best = np.max(val_acc)
    calc_best = maxi_best - tolerance
    result = val_acc >= calc_best
    valid_ks = ks[result]
    final = np.min(valid_ks)
    return final




def main():
    """Run and compare KNN experiments with and without normalization."""
    csv_path = Path(__file__).parent / "city_neighborhoods_knn_seed20251216.csv"
    df = pd.read_csv(csv_path)
    feature_cols = ["x_coord","y_coord","avg_income","traffic_index","noise_level","green_area_percent","district_code"]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)

    # Split
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y, seed=123)

    ks = np.arange(1, 52, 2)

    train_acc = []
    val_acc = [] 
    for k in ks:
        #train
        train_pred = knn_predict(X_train,y_train, X_train, k)
        train_score = accuracy(y_train, train_pred)
        train_acc.append(train_score)

        #validation
        val_pred = knn_predict(X_train,y_train, X_val, k)
        val_score = accuracy(y_val, val_pred)
        val_acc.append(val_score)
    train_acc = np.array(train_acc)
    val_acc = np.array(val_acc)

        
        



    best_k = select_k_by_validation(val_acc, ks)
    test_pred = knn_predict(X_train, y_train, X_test, best_k)
    test_acc = accuracy(y_test, test_pred)


    mu,sigma = zscore_fit(X_train)
    X_train_norm = zscore_transform(X_train, mu, sigma)
    X_val_norm = zscore_transform(X_val, mu, sigma)
    X_test_norm = zscore_transform(X_test, mu, sigma)

    Z_train_acc = []
    Z_val_acc = [] 
    for k in ks:
        #train
        Z_train_pred = knn_predict(X_train_norm,y_train, X_train_norm, k)
        Z_train_score = accuracy(y_train, Z_train_pred)
        Z_train_acc.append(Z_train_score)

        #validation
        Z_val_pred = knn_predict(X_train_norm,y_train, X_val_norm, k)
        Z_val_score = accuracy(y_val, Z_val_pred)
        Z_val_acc.append(Z_val_score)
    Z_train_acc = np.array(Z_train_acc)
    Z_val_acc = np.array(Z_val_acc)

    Z_best_k = select_k_by_validation(Z_val_acc, ks)
    Z_test_pred = knn_predict(X_train_norm, y_train, X_test_norm, Z_best_k)
    Z_test_acc = accuracy(y_test, Z_test_pred)

    print("Without normalization:")
    print("Best K:", best_k)
    print("Test Accuracy:", test_acc)

    print("With normalization:")
    print("Best K:", Z_best_k)
    print("Test Accuracy:", Z_test_acc)

    #matlb
    # Without normalization
    plt.figure()
    plt.plot(ks, train_acc, label="Train")
    plt.plot(ks, val_acc, label="Validation")
    plt.xlabel("K")
    plt.ylabel("Accuracy")
    plt.title("KNN Without Normalization")
    plt.legend()
    plt.ylim(0.5, 1.05)
    plt.grid(True)

    # With normalization
    plt.figure()
    plt.plot(ks, Z_train_acc, label="Train")
    plt.plot(ks, Z_val_acc, label="Validation")
    plt.xlabel("K")
    plt.ylabel("Accuracy")
    plt.title("KNN With Normalization")
    plt.legend()
    plt.ylim(0.5, 1.05)
    plt.grid(True)


    results_table = pd.DataFrame({
        "K": ks,
        "Train without norm": train_acc,
        "Validation without norm": val_acc,
        "Train with norm": Z_train_acc,
        "Validation with norm": Z_val_acc
    })

    print(results_table.to_string(index=False))

    plt.show()




""" --------------------Conclusions-------------------- 
        

# Conclusions

The results show that normalization significantly improved the performance of the KNN model.

Without normalization, the selected K was 1, and the test accuracy was 76.67%. After applying Z-Score normalization, the selected K was 39, and the test accuracy increased to 93.89%.

This represents an improvement of 17.22 percentage points. The graphs also show that the normalized model achieved higher and more stable validation accuracy across different K values.

### Why is KNN sensitive to feature scales?

KNN is based on calculating distances between data points. Features with larger numerical ranges can have a greater influence on the distance calculation than other features. Normalization brings the features to a similar scale and reduces this problem.

### How can district_code dominate without normalization?

If the differences between district_code values are significantly larger than those of other features, this feature may dominate the Euclidean distance calculation and reduce the influence of other features.

Z-Score normalization reduces the influence of scale differences. However, if district_code represents a categorical identifier, normalization alone does not make numerical distances between district codes meaningful.

### Overfitting

Signs of overfitting can be observed when K=1, especially in the model without normalization.

The training accuracy is 100%, while the validation accuracy is approximately 73.3%.

This happens because each training sample finds itself as its nearest neighbor. As a result, the model performs very well on the training data but is less effective at predicting new data.

### Underfitting

Signs of underfitting can be observed in the model without normalization when K is large, for example, K=35.

At this point, the training accuracy is approximately 70%, and the validation accuracy is approximately 56%.

When K is too large, the model may include distant and less relevant neighbors in the majority vote. As a result, the model may lose its ability to distinguish between different classes.

After normalization, there are no clear signs of underfitting within the tested range of K values.

### Which K was selected and why?

Without normalization, K=1 was selected because it was the smallest K whose validation accuracy was within 0.005 of the maximum validation accuracy.

After normalization, K=39 was selected because it was the smallest K whose validation accuracy was within 0.005 of the maximum validation accuracy.

This selection method reduces the risk of choosing K based on a random accuracy peak.

### Results Comparison

| Metric                      | Without Normalization | With Normalization |
|-----------------------------|----------------------:|-------------------:|
| Selected K                  |                     1 |                 39 |
| Test Accuracy               |                76.67% |             93.89% |
| Maximum Validation Accuracy |                ~73.3% |             ~90.5% |

### Final Conclusion

Based on the experiment, Z-Score normalization significantly improved the accuracy and stability of the KNN model on this dataset.

Normalization reduced the influence of differences in feature scales, improved the model's ability to generalize to new data, and reduced the gap between training and validation accuracy.

Overall, the normalized model achieved better results, with an improvement of 17.22 percentage points in test accuracy.


"""

if __name__ == "__main__":
    main()
