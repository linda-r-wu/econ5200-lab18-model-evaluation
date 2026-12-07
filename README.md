[README.md](https://github.com/user-attachments/files/35994056/README.md)
# Model Evaluation: A Metric That Chose Itself

## Objective

I compared three models to see how the choice of metric, uncertainty and mistake costs changes which model looks best.

## Methodology

- I fitted logistic regression, random forest and gradient boosting models and scored them on the same 3,000 test rows.
- I compared accuracy, ROC AUC, average precision and minimum cost, with a missed case costing 10 times a false alarm.
- I used bootstrap resampling to calculate confidence intervals for each score.
- I compared net benefit across decision thresholds, including 1/11 for the 10:1 cost ratio.
- I wrote a paired bootstrap that scores both models on the same resampled rows and calculates an interval on their difference.
- I saved the evaluation functions in `src/evaluation.py`.

## Key Findings

Each model won on a different measure. Boosting had the highest accuracy at 0.8923 and average precision at 0.7185. The forest had the highest ROC AUC at 0.8980, while logistic regression had the lowest minimum cost at 0.4347. That minimum cost was selected by searching thresholds on the test set, so it can look better than the cost on new data.

The forest's ROC AUC interval was 0.8837 to 0.9120. Its paired AUC lead over boosting was 0.0078, with an interval from 0.0020 to 0.0135. This supported the forest's lead even though the models' separate intervals overlapped.

At the threshold of 1/11, logistic regression had a net benefit of 0.1339 compared with 0.0954 for treating everyone.

I found that the highest score alone is not enough to declare a winner. I need to choose the metric based on the decision being made and use paired intervals to check whether the differences are clear.
