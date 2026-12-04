# Phishing Email Detection Model

A local educational machine-learning project that classifies email text as
`Phishing` or `Safe`.

## No external dataset download

The labelled sample emails are included in `create_dataset.py`.
Run it to generate `emails_dataset.csv` locally.

The examples are synthetic and designed to demonstrate the ML workflow.
They are not a substitute for a large, diverse, independently labelled
real-world email dataset.

## Project files

- `create_dataset.py` - creates the local CSV dataset
- `emails_dataset.csv` - labelled sample emails
- `main.py` - feature extraction, training, evaluation and prediction
- `requirements.txt` - Python dependencies

## Run in VS Code on Windows

Open this folder in VS Code and run these commands in the terminal:

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python create_dataset.py
python main.py
```

If PowerShell blocks environment activation, skip activation and run the
pip and Python commands directly.

## What the model does

1. Loads the local CSV dataset.
2. Splits the data into training and test sets.
3. Converts email text into TF-IDF features.
4. Extracts URL count, suspicious keyword count, IP URL indicator,
   URL shortener indicator, exclamation count and uppercase ratio.
5. Trains a Logistic Regression classifier.
6. Prints accuracy and a classification report.
7. Displays and saves a confusion matrix.
8. Accepts new email text for prediction.

## Limitations

The dataset is small and synthetic. A high test score on this dataset
does not demonstrate real-world reliability. Add a larger, diverse,
properly labelled dataset and evaluate it on unseen emails before use.

This project does not open links, inspect attachments, authenticate
senders, or check domains against threat intelligence feeds.
Do not paste confidential emails into an untrusted environment.
