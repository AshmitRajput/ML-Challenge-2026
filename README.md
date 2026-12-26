# Business Entity Matching | Amazon ML Challenge 2026

Finding records of the same business across three noisy sources that share no common ID. For each Source 1 record, the goal is to find its matches in Sources 2 and 3.

This notebook is my baseline study: how far can simple text similarity go?

## Pipeline

1. Sample Source 1 records, their true matches and some unrelated "noise" records
2. Normalize names and addresses (accents, punctuation, legal suffixes, street abbreviations)
3. Block by country to limit candidate pairs
4. Score each pair and pick the threshold with the best F0.5
5. Compare four methods

## Results

Pair-level scores on a small sample (about 1,000 Source 1 records and 4,900 candidates):

| Method | F0.5 | Precision | Recall |
|---|---|---|---|
| TF-IDF, character 2-4 grams | **0.972** | 0.996 | 0.886 |
| Jaccard (name and address) | 0.939 | 0.992 | 0.773 |
| MiniLM sentence embeddings | 0.938 | 0.983 | 0.791 |
| Exact name match | 0.630 | 0.993 | 0.256 |

**These are optimistic and are not competition scores.** The full problem has millions of candidates, so there are far more chances for false matches.

## Where I fell short

- **Scale:** I never ran the full dataset. Country blocking still compares every pair within a country, which won't scale.
- **Evaluation:** The challenge scores macro F0.5 per Source 1 record. I measured it over pairs, and tuned thresholds on the same data I reported.
- **Modelling:** I compared similarity scores one at a time instead of training a classifier that combines them.
- **Completeness:** This notebook stops before test-set predictions.

## What I learnt

- A simple method can beat a neural one. Character n-grams did better here than general-purpose embeddings.
- Exact matching is precise but misses most real matches.
- Because F0.5 favours precision, the threshold matters as much as the score.
- A validation setup has to look like the real task, or a high score means little.

## Next steps

- Better candidate generation (n-gram retrieval within each country)
- A LightGBM or XGBoost classifier on name, address and embedding similarities
- A held-out split scored with macro F0.5
- Keep only the best Source 1 match for each Source 2/3 record

## Run it

Needs `pandas`, `numpy`, `scikit-learn` and `sentence-transformers`. Download the challenge data separately and update the file paths in the notebook.
