# House Loan Analysis

A notebook experiment on binary loan-default classification. The notebook
loads a prepared CSV, explores class imbalance, applies SMOTE to the training
split, trains a neural network, and plots evaluation results.

## Data

The notebook expects `loan_data.csv` in the working directory. That file is
not included in this repository. Supply a dataset you are authorized to use
with a binary `TARGET` column and the feature columns expected by the
notebook. Do not commit personal or financial data.

## Run

Python 3.10 to 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

Open `House_loan_Data_analyst.ipynb` and run the cells after placing the CSV
in the expected location.

## Limitations

This is an exploratory notebook, not a lending decision system. Its reported
metrics are not a validated estimate of real-world performance. Review the
preprocessing, threshold selection, fairness, and leakage risks before
interpreting any output.
