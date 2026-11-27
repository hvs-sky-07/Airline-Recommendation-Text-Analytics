# Airline Customer Recommendation Prediction

Predicting whether airline passengers recommend an airline from 23,171 reviews, comparing service ratings, review text and both combined with machine learning and text analytics in Python.

![Model comparison](images/model_comparison.png)

## Results at a glance

| Measure | Result |
|---|---|
| Reviews analysed | 23,171 (2012 to 2023) |
| Best model | Random Forest on ratings plus text: F1 0.930, ROC-AUC 0.984, accuracy 95.4% |
| Ratings vs text | Best ratings-only F1 0.922 vs best text-only F1 0.839 |
| Strongest driver | Value for Money (38.4% of Random Forest importance) |
| Robustness | F1 rose to 0.969 when tested only on extreme ratings the model never trained on |

## Business problem

Airlines collect thousands of reviews but often can't tell which parts of the service turn a passenger into someone who recommends them. This project asks which service ratings and which review language predict recommendation, and whether adding text improves on ratings alone.

## Data

23,171 airline reviews with seven service ratings, an overall rating, traveller and seat type, airline, review text and a Recommended (yes/no) label. The dataset was provided for the module and is not included; see [`data/README.md`](data/README.md).

## Approach

Following the CRISP-DM process:

- **Data preparation:** recoded 1,185 invalid zero ratings as missing, filled 17 to 21% missing ratings with distance-weighted KNN imputation, and kept structural missingness (74.5% for WiFi, which many routes don't offer) as absence indicators.
- **Text processing:** cleaning, stop-word removal that keeps negation words, lemmatisation, TF-IDF features, and sentiment scores from VADER and TextBlob.
- **Modelling:** Logistic Regression and Random Forest, each tuned with 5-fold GridSearchCV on F1, trained on three feature sets (ratings, text, combined), giving six models in total.
- **Evaluation:** F1 as the main metric because of the 2:1 class imbalance, ROC-AUC as the second metric, and a rating-stratified robustness test.
- **Theme analysis:** tagged complaint themes in negative reviews, with 95% Wilson confidence intervals by airline and traveller type.

## Key findings

![Feature dominance in the combined model](images/feature_dominance.png)

- **Ratings carry most of the signal:** in the best model, 58.7% of importance comes from service ratings, 21.4% from sentiment scores and 19.2% from TF-IDF terms.
- **Text adds a small but real gain:** about 0.9 percentage points of F1 on top of ratings alone.
- **Value for Money matters most,** followed by Ground Service (23.7%) and Cabin Staff Service (15.1%). The indicators for missing WiFi and entertainment add only 0.3%.
- **Customer service and delays** are the most common themes in negative reviews.
- **Recommendations:** make Economy Class service more consistent, set clearer value expectations on fares and inclusions, and target WiFi investment at the routes and travellers who use it.

![Complaint themes in not-recommended reviews](images/complaint_reasons.png)

## Tools

Python · pandas · scikit-learn · NLTK (VADER) · TextBlob · scipy · matplotlib · seaborn · wordcloud · Jupyter

## Repository structure

```
├── notebook/airline_recommendation_analysis.ipynb   # full analysis with outputs and 24 figures
├── data/README.md                                   # data description
├── report/                                          # full written report (PDF)
├── images/                                          # figures used in this README
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
```

Place the dataset next to the notebook (see [`data/README.md`](data/README.md)), then run `notebook/airline_recommendation_analysis.ipynb` from top to bottom. The NLTK resources it needs are downloaded automatically.

The notebook is saved with its outputs, so you can read the results and charts on GitHub without running it.

## Report

The full report, including the literature review, error analysis of the sentiment models and limitations, is in [`report/`](report/Airline_Customer_Recommendation_Report.pdf).

---

MSc Business Analytics coursework, Data Mining module, Queen's University Belfast (2026). By [Harsh Vikram Singh](https://www.linkedin.com/in/harsh-vikram-singh-20b455241/).
