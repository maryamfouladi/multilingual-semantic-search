# Multilingual Semantic Search

A small NLP project demonstrating multilingual semantic search between Persian and English using sentence embeddings.

## Overview

This project uses a multilingual Sentence Transformer model to represent sentences as dense vector embeddings and retrieve semantically similar sentences using cosine similarity.

The system can identify semantic relationships across Persian and English, even when the wording is different.

For example:

```text
Query:
امروز اصلا انرژی ندارم.

Top results:

0.5927 | I feel exhausted today.
0.5900 | امروز احساس خستگی زیادی دارم.
0.5764 | I am very tired today.
```

This demonstrates semantic similarity rather than simple keyword matching.

## Model

The project uses:

`paraphrase-multilingual-MiniLM-L12-v2`

from the Sentence Transformers library.

The model produces a **384-dimensional embedding** for each sentence.

## Features

* Multilingual sentence embeddings
* Persian-English semantic matching
* Cosine similarity
* Top-k semantic retrieval
* Interactive command-line search
* Top-1 Accuracy
* Top-3 Retrieval
* Mean Reciprocal Rank (MRR)

## Evaluation

The project includes a manually constructed evaluation dataset containing **15 queries** in Persian and English.

The queries cover several semantic categories, including:

* Fatigue and lack of energy
* Concern about the future
* Weather
* Laptop purchase
* Linguistics

The system was evaluated using:

* Top-1 Accuracy
* Top-3 Accuracy
* Mean Reciprocal Rank (MRR)

### Results

| Metric         |      Result |
| -------------- | ----------: |
| Top-1 Accuracy | **100.00%** |
| Top-3 Accuracy | **100.00%** |
| MRR            |  **1.0000** |

These results are based on a small manually constructed evaluation set and are intended as a demonstration of the retrieval pipeline rather than as a large-scale benchmark.

## Installation

Create and activate a Python virtual environment:

```bash
python3 -m venv nlp_env
source nlp_env/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the interactive semantic search:

```bash
python3 semantic_search.py
```

Then enter a sentence when prompted:

```text
Enter your query (or type 'exit' to quit):
```

For example:

```text
امروز اصلا انرژی ندارم
```

The system returns the three most semantically similar sentences.

Type `exit` to quit.

## Evaluation

Run:

```bash
python3 evaluate.py
```

The evaluation script reports:

* Top-3 retrieved results
* Top-1 semantic match
* Top-3 semantic match
* First acceptable result rank
* Top-1 Accuracy
* Top-3 Accuracy
* MRR

## Project Structure

```text
multilingual-semantic-search/
├── semantic_search.py
├── evaluate.py
├── requirements.txt
└── README.md
```

### `semantic_search.py`

Interactive semantic search using multilingual sentence embeddings and cosine similarity.

### `evaluate.py`

Evaluation script for Top-1 Accuracy, Top-3 Accuracy, and MRR.

### `requirements.txt`

Python dependencies required to run the project.

## Technologies

* Python
* Sentence Transformers
* PyTorch
* Cosine Similarity
* Multilingual NLP
* Semantic Search
* Sentence Embeddings

## Future Work

* Larger multilingual evaluation datasets
* Public benchmark datasets
* More Persian NLP examples
* Semantic search over larger document collections
* Visualization of sentence embeddings
* Comparison of multilingual embedding models
* Retrieval-augmented applications

## Author

**Maryam Fouladi, PhD**

PhD in Linguistics (Psycholinguistics)

Research interests include multilingual NLP, semantic representation, psycholinguistics, and language technology.

