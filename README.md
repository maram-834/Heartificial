# Heartificial

A web app that estimates heart disease risk from 13 clinical measurements, using a random forest model. Team project.

Built with Python, Flask, scikit-learn, HTML, CSS and JavaScript.

> For educational use only. It is not a medical device and does not replace a doctor's advice.

## Features

- Sign up and log in, with passwords stored as hashes
- A form for the 13 measurements, such as age, chest pain type, resting blood pressure, cholesterol and maximum heart rate
- A high or low risk result, with the probability of each
- A downloadable text report

## How it works

1. The form sends the measurements to the `/api/predict` endpoint, which only works for logged-in users.
2. A trained random forest of 100 decision trees returns the prediction and its probabilities.
3. The page shows the risk level, the probabilities and a short recommendation.

The app code is in [`app.py`](app.py), and the trained model is saved in `heart_disease_rf_model.pkl`.

## Run it

Use Python 3.12. The scikit-learn version is fixed to the one the model was trained with.

```bash
git clone https://github.com/maram-834/Heartificial.git
cd Heartificial
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000 and create an account.

## Limitations

- Accounts are saved in a local file, not a database, so this is a demo and not ready for real users.
- The training code and the model's test results are not in this repository.
