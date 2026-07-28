# Character Language Models

A collection of character-level language model implementations built while studying neural language modeling concepts in PyTorch. This repository focuses on understanding how character-based models learn patterns from text and generate new sequences.

---

## Implemented

### Bigram Language Model

A statistical character-level language model where the probability of the next character depends only on the current character.

### Features

- Character-level vocabulary creation
- Bigram frequency matrix construction
- Probability matrix computation
- Laplace (add-one) smoothing
- Random name generation using `torch.multinomial`
- Negative Log-Likelihood (NLL) calculation
- Bigram count matrix visualization

---

## Project Structure

```text
character-language-models/
│
├── bigram/
│   ├── Bigram.ipynb
│   └── working.md
├── MLP/
│   ├── MLP.ipynb
│   └── working.md
└── assets
    └── names.txt
```

---

## Dataset

The model is trained on a list of names (`names.txt`), where each name is treated as a sequence of characters.

Special start (`.`) and end (`.`) tokens are added to every name to learn valid sequence boundaries.

---

## Concepts Covered

- Character encoding
- Vocabulary mapping (`stoi` / `itos`)
- Bigram counting
- Probability normalization
- Sampling from probability distributions
- Laplace smoothing
- Negative Log-Likelihood (NLL)
- Character-level text generation

---

## Tech Stack

- Python
- PyTorch
- Matplotlib
- Jupyter Notebook

---

## Sample Workflow

1. Load the dataset
2. Build the vocabulary
3. Count all character transitions
4. Convert counts into probabilities
5. Apply Laplace smoothing
6. Sample new names from the probability distribution
7. Evaluate the model using Negative Log-Likelihood

---

## Learning Purpose

This repository is intended for educational purposes and documents the implementation of a character-level bigram language model to better understand the fundamentals of probabilistic text generation and neural language modeling.
