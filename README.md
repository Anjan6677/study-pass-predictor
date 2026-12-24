# Study Pass Predictor 🎓

A small machine-learning learning project by Anjan Halder, built while studying toward becoming an AI engineer.

It predicts whether a student will **pass (1)** or **fail (0)** from two inputs:

- daily study hours
- previous exam marks

## What it uses

- Python
- NumPy
- scikit-learn (`DecisionTreeClassifier`, `train_test_split`, `accuracy_score`, `confusion_matrix`)

## How it works

1. A tiny dataset of 15 rows: `[study hours, previous marks]` → pass/fail.
2. `train_test_split` holds out 30% of the data for testing (`random_state=42` so the split is reproducible).
3. A decision tree is trained on the remaining 70%.
4. Accuracy and a confusion matrix are printed for the held-out test data.
5. A final prediction is made for a sample student (4.0 hours, 65 previous marks).

## Run it

```bash
pip install numpy scikit-learn
python main.py
```

## Example output

```text
Test predictions: [1 1 1 0 1]
Actual:           [1 1 1 0 1]
Accuracy: 1.0
Confusion matrix:
 [[1 0]
 [0 4]]
আমার prediction (1=pass, 0=fail): 1
```

## Honest note

The dataset is only 15 hand-made toy rows, so the 1.0 test accuracy does **not** mean this is a good real-world model. This project exists to practice the core ML workflow: features → train/test split → train → evaluate with accuracy and a confusion matrix.

## Concepts practiced

- Classification vs regression
- Features (`X`) and labels (`y`)
- Train/test split and why test data must stay unseen during training
- Decision trees learning a boundary from data
- Accuracy and confusion matrix
