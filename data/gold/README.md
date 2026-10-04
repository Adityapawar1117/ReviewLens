# Gold set (you create this)

Purpose: measure sentiment accuracy honestly and avoid circular rating-vs-sentiment results.

1. Take 200-300 reviews from your real dataset (stratified: some from every star level).
2. Hide the star rating while labelling, so ratings cannot bias your labels.
3. Save as `data/gold/gold_reviews.csv` with columns `review_id,review_text,gold_sentiment`
   (positive / neutral / negative). If a friend labels 50 of the same reviews, compute agreement.
4. `sentiment/evaluator.py` reports precision, recall, F1 and a confusion matrix against this file.

The CSV is git-ignored because it may contain real review text.
