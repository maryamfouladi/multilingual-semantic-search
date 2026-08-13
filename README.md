````markdown
# Multilingual Semantic Search

A small NLP project demonstrating multilingual semantic search using sentence embeddings.

## Overview

This project uses a multilingual Sentence Transformer model to represent sentences as dense vector embeddings and retrieve semantically similar sentences.

The system can compare sentences across Persian and English, even when the wording is different.

For example:

> Query: امروز خیلی خسته‌ام و انرژی ندارم

The system retrieves:

```text
0.8098 | I am very tired today.
0.8071 | امروز احساس خستگی زیادی دارم.
0.7875 | من امروز خیلی خسته‌ام.
````

This demonstrates that semantic similarity can be captured across languages rather than relying only on exact word matching.

## Model

The project uses:

`paraphrase-multilingual-MiniLM-L12-v2`

from the Sentence Transformers library.

The model produces a **384-dimensional embedding** for each sentence.

## Features

* Multilingual sentence embeddings
* Persian–English semantic matching
* Cosine similarity
* Top-k semantic retrieval
* Interactive command-line search
* Simple and reproducible Python implementation

## Example

```text
Query:
من درباره آینده خیلی نگرانم.

Top matches:

0.9413 | من درباره آینده‌ام نگرانم.
0.9011 | I am worried about my future.
```

The English sentence is retrieved as a semantically related sentence even though the query is written in Persian.

## Evaluation

A small manually constructed evaluation set was used to test semantic retrieval.

The system achieved:

**Top-1 Accuracy: 100%**

on the initial five-query evaluation set.

The evaluation is intended as a small demonstration rather than a benchmark.

## Installation

Create and activate a Python virtual environment:

```bash
python3 -m venv nlp_env
source nlp_env/bin/activate
```

Install the required package:

```bash
pip install sentence-transformers
```

## Usage

Run:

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

Type:

```text
exit
```

to quit.

## Project Structure

```text
multilingual-semantic-search/
│
├── semantic_search.py
└── README.md
```

## Technologies

* Python
* Sentence Transformers
* PyTorch
* Cosine Similarity
* Multilingual NLP
* Semantic Search
* Sentence Embeddings

## Future Work

Possible extensions include:

* Larger multilingual evaluation datasets
* More Persian NLP examples
* Quantitative evaluation with precision, recall, and MRR
* Semantic search over larger document collections
* Visualization of sentence embeddings
* Comparison of multiple multilingual embedding models
* Retrieval-augmented applications

## Author

**Maryam Fouladi, PhD**

PhD in Linguistics (Psycholinguistics)

Research interests include multilingual NLP, semantic representation, psycholinguistics, and language technology.

```
```

