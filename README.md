# Hybrid Intrusion Detection System — Random Forest + Neural Network

A two-layer hybrid machine learning system for network intrusion detection, trained and evaluated on the **NSL-KDD dataset**. The system uses Random Forest as a fast first-pass classifier and delegates uncertain predictions to a Neural Network for deeper analysis — balancing speed and accuracy.

---

## How It Works

Most classifiers treat every prediction the same way. This system takes a smarter approach:

1. **Layer 1 — Random Forest**: Classifies all network traffic. Predictions above a confidence threshold (80%) are accepted immediately.
2. **Layer 2 — Neural Network (MLP)**: Only processes the uncertain cases that the Random Forest wasn't confident about.
3. **Hybrid Output**: Combines both results into a final prediction.

This means the Neural Network's slower computation is only spent where it's actually needed.

```
Network Traffic
      │
      ▼
 Random Forest ──── confidence ≥ 80% ──► Final Prediction
      │
  confidence < 80%
      │
      ▼
 Neural Network ──────────────────────► Final Prediction
```

---

## Results

| Method | Accuracy | Notes |
|---|---|---|
| Random Forest only | ~99% | Fast, slight misses on edge cases |
| Neural Network only | ~98% | Slower, handles ambiguity better |
| **Hybrid System** | **~99%** | Best of both — speed + accuracy |

- **False Positive Rate (FPR)** and **False Negative Rate (FNR)** are printed at runtime.
- Only the uncertain subset (~few %) gets routed to the slower Neural Network.

---

## Dataset

**NSL-KDD** — an improved version of the KDD Cup 1999 dataset, widely used for evaluating network intrusion detection systems.

- `KDDTrain+.txt` — 125,973 training samples
- `KDDTest+.txt` — 22,544 test samples
- 41 features per sample (network connection attributes)
- Binary classification: `normal` vs `attack`

---

## Requirements

Python 3.8 or higher is recommended.

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn graphviz
```

You also need Graphviz installed on your system for the decision tree visualization:
- **Mac**: `brew install graphviz`
- **Windows**: Download from [graphviz.org](https://graphviz.org/download/)

---

## How to Run

1. Clone this repository
2. Place the dataset files in the project folder:
   - `KDDTrain+.txt`
   - `KDDTest+.txt`
3. Run the script:

```bash
python Assignment_1.py
```

Training takes approximately **1–3 minutes** for Random Forest and **3–5 minutes** for the Neural Network.

---

## Output Files

| File | Description |
|---|---|
| `confusion_matrix_hybrid.png` | Confusion matrix heatmap for the hybrid model |
| `rf_feature_importance.png` | Top 10 most important features from Random Forest |
| `random_forest_tree.png` | Visualization of one decision tree from the forest |
| `accuracy_comparison.png` | Bar chart comparing RF, NN, and Hybrid accuracy |
| `results_comparison.csv` | Accuracy and timing summary for all three methods |
| `detailed_predictions.csv` | Per-sample predictions from all models with uncertainty flags |

---

## Project Structure

```
├── Assignment_1.py          # Main script
├── KDDTrain+.txt            # Training dataset
├── KDDTest+.txt             # Test dataset
├── NSL-KDD-Dataset-master/  # Dataset reference files
└── README.md
```

---

## Key Concepts

- **Random Forest**: Ensemble of decision trees that votes on a final prediction. Fast and interpretable.
- **MLP Neural Network**: Multi-layer perceptron with ReLU activation, trained with backpropagation.
- **Confidence Thresholding**: Predictions with max class probability below 0.8 are flagged as uncertain.
- **Label Encoding**: Categorical features (`protocol_type`, `service`, `flag`) are numerically encoded.

---

## Built With

- [scikit-learn](https://scikit-learn.org/) — RandomForestClassifier, MLPClassifier
- [pandas](https://pandas.pydata.org/) — data loading and preprocessing
- [matplotlib](https://matplotlib.org/) / [seaborn](https://seaborn.pydata.org/) — visualizations
- [graphviz](https://graphviz.org/) — decision tree rendering
