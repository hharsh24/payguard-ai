# PayGuard AI

Nobody can check every payment by hand. PayGuard AI picks out the few that look suspicious, tells you
why, and helps you look into them.

It runs on your own computer. No GPU, no API key, no cloud account.

![The overview page: 332 of 20,019 payments need a decision](docs/overview.jpg)

> **The data is not real.** Every payment here is synthetic, made by a simulator in the style of
> PaySim. The results show how the project works, not how it would do at a real bank.

## What you can do with it

- **See what needs attention.** Every payment gets a risk score from 0 to 100, and the riskiest come
  first.
- **Find out why.** Open a payment to see what pushed its score up or down.
- **Ask questions.** A small assistant answers questions about the open case. It follows fixed rules
  and is not a chatbot like ChatGPT.
- **Follow the money.** See which accounts are linked and where the money collects.
- **Score your own payments.** Type one in or upload a CSV file.
- **Train it again.** Use new simulated data or a PaySim file.

![The network page: a group of accounts sending money to one collector](docs/network.jpg)

## Run it

You need Python 3.11 or newer. Open a terminal in the project folder.

**Windows (PowerShell)**

```powershell
python -m venv "$HOME\venvs\payguard"
& "$HOME\venvs\payguard\Scripts\python" -m pip install -r requirements.txt
& "$HOME\venvs\payguard\Scripts\python" run_pipeline.py
& "$HOME\venvs\payguard\Scripts\python" -m streamlit run app.py
```

**Linux or WSL**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_pipeline.py
.venv/bin/python -m streamlit run app.py
```

Then open http://localhost:8501.

`run_pipeline.py` creates the data and trains the models. You only need it once.

**Using PyCharm?** Open the `payguard-ai` folder and choose
`C:\Users\<you>\venvs\payguard\Scripts\python.exe` as the interpreter. Start the dashboard from the
terminal, because the Run button on `app.py` won't open it.

## How well does it work?

The model learned from older payments and was tested on 20,019 newer ones it had never seen. 234 of
those were fraud.

- It caught **163 of the 234 frauds** (70%).
- It raised 332 alerts, and **about half were right** (49%).
- It missed 71 frauds. Most were planted to look like normal payments, and it caught only 2 of
  those 56.

| Model | PR-AUC | Precision | Recall |
|---|---|---|---|
| **XGBoost** (used for the score) | **0.614** | 0.49 | 0.70 |
| Logistic regression | 0.343 | 0.36 | 0.55 |
| Isolation Forest | 0.181 | 0.19 | 0.53 |

PR-AUC is the number to compare, because fraud is rare. Random guessing would score about 0.01.
Results also depend on the simulated data: across seven runs, XGBoost scored between 0.61 and 0.70.

## How it works

1. **Create the data:** 100,000 payments between accounts, about 1% of them fraud.
2. **Split by time:** train on the oldest payments and test on the newest, as in real life.
3. **Score each payment:** XGBoost gives the risk. At 50 a payment needs a review, and at 80 it
   should be held.
4. **Explain the score:** SHAP values show what mattered for that payment.
5. **Link the accounts:** NetworkX connects accounts that share flagged payments.

The code is in `payguard/`, the dashboard pages are in `views/`, and the tests are in `tests/`.
`run_pipeline.py` is the best place to start reading.

To run the 51 tests, use the Python from your environment:

```bash
python -m pytest
```

## Using the PaySim file from Kaggle

Download "Synthetic Financial Datasets For Fraud Detection" from Kaggle, put the CSV in `data/`, and
run:

```bash
python run_pipeline.py --csv data/your-file.csv
```

This was tested with a file in the same format, but not yet with the Kaggle file itself. Expect much
higher scores there, because its balance columns almost give the fraud away.

## Good to know

- It looks at one payment at a time and doesn't know a customer's history.
- It uses balances from after the payment, so it checks payments that have already happened.
- This is a learning project. Please don't use it to judge real people or real money.

## If something goes wrong

| You see | Try this |
|---|---|
| `No module named ...` | Use the Python from your environment, and run it from the `payguard-ai` folder |
| `The filename or extension is too long` | Create the environment in a short path, as in the Windows steps |
| Port 8501 is in use | Add `--server.port 8502` to the last command |
| "No trained model yet" | Run `run_pipeline.py` first |

## Credits

This project started from two open-source projects. Thank you to both authors.

- **[aldeeian/fraud-detection-ml](https://github.com/aldeeian/fraud-detection-ml)** is the starting
  point: the simulated payments, the balance checks, XGBoost with Isolation Forest, and the alert
  threshold explorer.
- **[Farhankhan-99/financial-fraud-detection](https://github.com/Farhankhan-99/financial-fraud-detection)**
  inspired the logistic regression comparison, the SHAP explanations, the risk levels and the case
  assistant.

The code was newly written around those ideas, with help from Claude, an AI assistant. What changed:

- **Fixed a data leak.** In the first project's simulator, one simple balance check found 66% of the
  fraud (in a 50,000-payment sample). Here, fraud and normal payments follow the same balance rules.
- **Made the test fairer.** It uses later payments instead of a random split.
- **Added** the 0 to 100 risk score, linked accounts, case notes and CSV scoring.
- **Left out** the LSTM model, because it read one payment's columns as if they were a time series.

Neither project had a license file in December 2026, so ask the authors before you reuse this work.

PaySim was created by E. A. Lopez-Rojas, A. Elmir and S. Axelsson ("PaySim: A financial mobile money
simulator for fraud detection", EMSS 2016).
