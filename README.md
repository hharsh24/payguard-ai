# PayGuard AI

Hi! I'm a fresher, still learning, and this is my fraud detection project.

I was curious about what I could build with Claude Code, and I wanted to understand how fraud
detection works. So I used it to make this app. It goes through thousands of payments, picks out the
few that look suspicious, and tells you why.

![The overview page: 332 of 20,019 payments need a decision](docs/overview.jpg)

**One thing first: the data isn't real.** All the payments are synthetic. They come from a simulator
in the style of PaySim, so please don't read the results as how it would do at a real bank.

## What you can do in the app

- See which payments need attention first. Each one gets a risk score from 0 to 100.
- Open a payment and see what made its score go up or down.
- Ask a small assistant about it. It follows fixed rules, so it's not a chatbot like ChatGPT.
- See which accounts are linked, and where the money is going.
- Type in your own payment, or upload a CSV, and get a score.
- Train the model again on new data.

Here's a group of accounts all sending money to the same place:

![The network page: a group of accounts sending money to one collector](docs/network.jpg)

## Try it yourself

You need Python 3.11 or newer. It runs on a normal laptop, with no GPU and no API key.

First, get the code:

```bash
git clone https://github.com/hharsh24/payguard-ai.git
cd payguard-ai
```

**Then on Windows (PowerShell)**

```powershell
python -m venv "$HOME\venvs\payguard"
& "$HOME\venvs\payguard\Scripts\python" -m pip install -r requirements.txt
& "$HOME\venvs\payguard\Scripts\python" run_pipeline.py
& "$HOME\venvs\payguard\Scripts\python" -m streamlit run app.py
```

**Or on Linux or WSL**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_pipeline.py
.venv/bin/python -m streamlit run app.py
```

Now open http://localhost:8501. The `run_pipeline.py` step makes the data and trains the model, so
you only need it the first time.

**On PyCharm?** Pick `C:\Users\<you>\venvs\payguard\Scripts\python.exe` as the interpreter, and start
the app from the terminal. The Run button on `app.py` won't open it.

## So, how good is it?

Decent, but not perfect. It learned from older payments and was then tested on 20,019 newer ones it
had never seen. 234 of those were fraud.

- It **caught 163 of the 234**, about 7 out of 10.
- It raised 332 alerts and **about half were right**, so there are still plenty of false alarms.
- It **missed 71**. Most of those were made to look like normal payments, and they're really hard to
  catch. There were 56 like that, and it got only 2.

| Model | PR-AUC | Precision | Recall |
|---|---|---|---|
| **XGBoost** (the one the app uses) | **0.614** | 0.49 | 0.70 |
| Logistic regression | 0.343 | 0.36 | 0.55 |
| Isolation Forest | 0.181 | 0.19 | 0.53 |

If you look at just one number, make it PR-AUC. Fraud is rare, so random guessing would only get about
0.01. The score also changes a bit with the data: over seven runs it was between 0.61 and 0.70.

## How it works

1. It makes 100,000 payments between accounts. About 1% are fraud, and they follow the same balance
   rules as normal payments, so there's no easy giveaway.
2. It trains on the older payments and tests on the newer ones, like it would happen in real life.
3. XGBoost gives every payment a risk score. From 50 it needs a review, and from 80 it should be held.
4. SHAP shows what mattered most for each score.
5. NetworkX links the accounts that share suspicious payments.

If you're learning too, start with `run_pipeline.py`. It shows the whole flow in one place. The main
code is in `payguard/` and the app pages are in `views/`.

There are 51 tests as well. Run them with `python -m pytest`, using the Python from your environment.

## Want to try the PaySim file from Kaggle?

Download "Synthetic Financial Datasets For Fraud Detection", put the CSV in `data/`, and run:

```bash
python run_pipeline.py --csv data/your-file.csv
```

It works with a file in the same format, but it hasn't been tested with the Kaggle file yet. Expect
much higher scores there, because the balance columns almost give the answer away.

## What it can't do

- It looks at one payment at a time, so it doesn't know a customer's history.
- It needs the balance after the payment, so it can't stop a payment before it happens.
- It's a learning project, so please don't use it on real people or real money.

## If you get stuck

| You see | Try this |
|---|---|
| `No module named ...` | Use the Python from your environment, inside the `payguard-ai` folder |
| `The filename or extension is too long` | Create the environment in a short path, like in the Windows steps |
| Port 8501 is in use | Add `--server.port 8502` to the last command |
| "No trained model yet" | Run `run_pipeline.py` first |

## What I read

I used these two projects as reference and reading material:

- [aldeeian/fraud-detection-ml](https://github.com/aldeeian/fraud-detection-ml)
- [Farhankhan-99/financial-fraud-detection](https://github.com/Farhankhan-99/financial-fraud-detection)

I'm still learning, so if you spot a mistake, open an issue and tell me!
