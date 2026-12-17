# Rossmann Retail Sales Prediction | Random Forest & Streamlit

**Python · pandas · scikit-learn · Streamlit · Regression**

Forecasting portfolio application for exploring store sales, estimating individual store-day sales and evaluating 12-week planning scenarios.

[Hosted app (deployment under verification)](https://sales-prediction-ai-k376thmymqszdcpioenwvo.streamlit.app/) · [Source code](app.py) · [Reproduce metrics](validate_predictions.py)

![Held-out actual versus predicted daily sales from the repository prediction export](prediction_evidence.png)

## Model evaluation

| Metric | Recomputed from held-out prediction export |
|---|---:|
| Prediction rows | 9,450 |
| R² | 0.9324 |
| Mean absolute error | 574.02 |
| Root mean squared error | 907.87 |
| Dates covered | Jan 24 – Jul 31, 2015 |

These figures were independently recomputed from the repository's `test_predictions.csv`; the model was not retrained. R² is explained variation, not classification accuracy.

## Business capabilities

| Module | Function |
|---|---|
| Sales dashboard | Upload historical Rossmann train.csv, inspect store filters, daily trends and top 20 stores. |
| Day-level estimation | Inputs include store, date, opening flag, promotion and holidays; estimates use saved Random Forest. |
| 12-week scenario | Visualize exported future assumptions and download store-level predictions. |
| Evaluation | Actual versus predicted, daily totals, error ranking, searchable store results and error export. |

## Application previews

![Sales dashboard](screenshots/sales-dashboard.png)
![Prediction preview](screenshots/single-day-prediction.png)
![Forecast preview](screenshots/12-week-forecast.png)
![Model results](screenshots/model-results.png)

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
python validate_predictions.py
```

See the application for required input schema. Load `model.pkl` only from a trusted source. The requirements pin scikit-learn 1.6.1 to match the original serialized model.

## Runtime verification — 17 Dec 2026

The original saved model loaded locally with scikit-learn 1.6.1 and returned a numeric prediction for a synthetic feature row. The application also passed Python syntax compilation. Model loading is now cached and failures are isolated to the affected prediction panel. The hosted Streamlit deployment still reported an application error after the repository update; a successful hosted rebuild and end-to-end prediction have not yet been verified.

## Limitations

12-week output is a historical-data scenario, not a validated future forecast. Promotions and holiday flags are assumed absent in those scenarios. Performance is measured on the provided holdout only, not on current market data; independent forward testing is required.
