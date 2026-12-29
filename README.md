# Machine Learning from Scratch

Machine learning algorithms implemented in NumPy to understand how they work, then verified against scikit-learn. This is an ongoing series, with new algorithms added over time.

## Algorithms

| Algorithm | What it covers | Check against scikit-learn |
|---|---|---|
| [Linear regression](linear_regression/) | Pseudo-inverse and gradient descent, learning rates, the effect of noise, simple vs multiple regression | Same slope and intercept from all three methods |
| [Logistic regression](logistic_regression/) | Sigmoid, log loss and gradient descent, applied to heart disease prediction | Closely matching coefficients and identical test predictions |

## Highlights

- **Linear regression:** gradient descent and the closed-form solution both reach a slope of 2.005 and an intercept of 3.112, on noisy data generated from `y = 2x + 3`.
- **Logistic regression:** 83.7% ± 4.9% accuracy in 5-fold cross-validation using scikit-learn's equivalent model. The from-scratch model scored 85.2% on a 61-patient test set, against a 54.1% baseline.
- **A bug worth knowing:** the logistic regression notebook reproduces a flipped gradient sign that made the loss rise every epoch, and shows the fix.
- **Checking the data first:** the labels in the Kaggle copy of the heart disease dataset appear to be inverted. The notebook shows the evidence and corrects for it.

## How each notebook works

1. Explain the math
2. Implement the algorithm in NumPy
3. Verify the result against scikit-learn
4. Test how it behaves, and note its limitations

## How to run

```bash
git clone https://github.com/tabibkhann/ml-from-scratch.git
cd ml-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook
```

Then open the notebook in any algorithm's folder and run all cells. The data is either generated in the notebook or included in its folder.
