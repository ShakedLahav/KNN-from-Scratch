# K-Nearest Neighbors From Scratch

## Project Overview

This project implements the K-Nearest Neighbors (KNN) classification algorithm from scratch using NumPy, without using Scikit-learn.

The main objective is to investigate the impact of Z-Score normalization on classification performance using a city neighborhoods dataset.

## Features

- KNN implementation from scratch
- Vectorized Euclidean distance calculation
- Z-Score normalization
- Majority voting and tie-breaking
- Train, validation, and test splitting
- Hyperparameter tuning
- Overfitting and underfitting analysis
- Performance visualization

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib

## Methodology

The dataset was divided into three subsets:

- Training: 60%
- Validation: 20%
- Testing: 20%

The model was evaluated using 26 odd K values ranging from 1 to 51.

Two experiments were conducted:

1. KNN without normalization.
2. KNN with Z-Score normalization.

The optimal K was selected using validation accuracy with a tolerance of 0.005.

## Results

| Metric | Without Normalization | With Normalization |
|---|---:|---:|
| Selected K | 1 | 39 |
| Test Accuracy | 76.67% | 93.89% |

Z-Score normalization improved test accuracy by **17.22 percentage points**.

## Key Findings

- KNN is sensitive to differences in feature scales.
- Small K values may lead to overfitting.
- Large K values may lead to underfitting.
- Normalization improved classification performance on the evaluated dataset.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Place the required dataset in the project directory and run:

```bash
python knn.py
```

## Acknowledgments

This project was developed as part of an academic machine learning assignment, using an instructor-provided starter template and dataset.