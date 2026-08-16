# Cross-Lingual Semantic Similarity Analysis

A small NLP project exploring semantic similarity between Persian and English sentences using multilingual sentence embeddings.

## Overview

This project demonstrates how a multilingual Sentence Transformer can represent Persian and English sentences in a shared semantic embedding space.

The experiment compares semantically related Persian-English sentence pairs using cosine similarity.

The goal is to explore whether a pretrained multilingual model can capture cross-lingual semantic relationships without explicit translation.

## Objective

The main objective is to investigate cross-lingual semantic alignment between Persian and English using sentence embeddings.

The project focuses on:

* Multilingual sentence representation
* Cross-lingual semantic similarity
* Sentence embeddings
* Cosine similarity
* Persian-English NLP

## Model

**Model:** `paraphrase-multilingual-MiniLM-L12-v2`

The model is provided through the Sentence Transformers framework and supports multilingual sentence embeddings.

## Method

For each Persian-English sentence pair:

1. The Persian sentence is encoded into a dense vector representation.
2. The English sentence is encoded into a dense vector representation.
3. Cosine similarity is calculated between the two embeddings.
4. The resulting score is used as an indicator of semantic alignment.

Higher cosine similarity indicates greater similarity in the embedding space.

## Experimental Data

The experiment uses three manually selected Persian-English sentence pairs:

| Pair | Persian                          | English                       |
| ---- | -------------------------------- | ----------------------------- |
| 1    | من امروز خیلی خسته‌ام.           | I am very tired today.        |
| 2    | من درباره آینده‌ام نگرانم.       | I am worried about my future. |
| 3    | او در حال مطالعه زبان‌شناسی است. | She is studying linguistics.  |

## Results

| Pair        | Cosine Similarity |
| ----------- | ----------------: |
| Pair 1      |            0.9730 |
| Pair 2      |            0.9796 |
| Pair 3      |            0.7697 |
| **Average** |        **0.9075** |

**Highest similarity:** 0.9796
**Lowest similarity:** 0.7697

## Interpretation

The results show strong semantic alignment for the first two sentence pairs, with similarity scores above 0.97.

The third pair produced a lower score of 0.7697. This demonstrates that cross-lingual similarity is not uniform across all sentence pairs, even when the sentences are semantically related.

The results should be interpreted as an exploratory experiment rather than a formal evaluation of model accuracy.

The average score of 0.9075 is the mean cosine similarity across the three manually selected sentence pairs. It should **not** be interpreted as classification accuracy or model accuracy.

## Limitations

This experiment has several important limitations:

* The dataset contains only three sentence pairs.
* The sentence pairs were manually selected rather than sampled from a benchmark dataset.
* No statistical significance testing was performed.
* The experiment does not compare multiple multilingual models.
* Cosine similarity alone does not provide a complete evaluation of cross-lingual semantic understanding.

Therefore, the results are exploratory and should not be generalized to overall model performance.

## Future Work

Potential extensions include:

* Testing the model on a larger Persian-English dataset
* Comparing multiple multilingual embedding models
* Evaluating performance against human similarity judgments
* Using established multilingual semantic similarity benchmarks
* Investigating linguistic factors that affect cross-lingual similarity
* Visualizing sentence embeddings in a lower-dimensional space

## Technologies

* Python
* Sentence Transformers
* PyTorch
* Transformers
* Multilingual Sentence Embeddings
* Cosine Similarity

## How to Run

Create and activate a Python virtual environment, then install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python3 embedding_analysis.py
```

## Project Structure

```text
cross-lingual-embedding-analysis/
├── embedding_analysis.py
├── README.md
└── requirements.txt
```

## Author

**Maryam Fouladi, PhD**

Linguistics | Psycholinguistics | Computational Linguistics | NLP

This project represents an exploratory step toward applying linguistic expertise to computational and multilingual NLP.

