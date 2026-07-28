# Multilayer Perceptron (MLP) Character Language Model

A character-level neural language model that predicts the next character using a fixed-length context window and a Multilayer Perceptron (MLP). This implementation extends the Bigram model by learning distributed character embeddings and nonlinear relationships between characters.

> **Note:** This implementation is based on concepts presented in Andrej Karpathy's *Neural Networks: Zero to Hero* series and is recreated for learning and educational purposes.

---

## Overview

Unlike a Bigram model, which only considers the previous character, this model predicts the next character using the **three preceding characters** as context.

Each character is represented by a learnable embedding vector, and the concatenated embeddings are passed through a hidden neural network before predicting the next character.

---

## Features

- Character-level language modeling
- Learnable character embeddings
- Fixed context window (`block_size = 3`)
- Multilayer Perceptron (MLP)
- Hidden layer with **tanh** activation
- Mini-batch gradient descent
- Cross-Entropy Loss
- Backpropagation using PyTorch Autograd
- Learning rate scheduling
- Random name generation by autoregressive sampling

---

## Model Architecture

```
Context Characters
        │
        ▼
Character Embedding Layer
        │
        ▼
Embedding Concatenation
        │
        ▼
Linear Layer
        │
        ▼
tanh Activation
        │
        ▼
Output Linear Layer
        │
        ▼
Softmax
        │
        ▼
Next Character Prediction
```

---

## Hyperparameters

| Parameter | Value |
|-----------|------:|
| Context Length | 3 |
| Embedding Dimension | 10 |
| Hidden Neurons | 200 |
| Mini Batch Size | 32 |
| Learning Rate | 0.1 → 0.01 |
| Training Steps | 200,000 |

---

## Concepts Covered

- Character embeddings
- Context-based prediction
- Sliding context window
- Feedforward neural networks
- Forward propagation
- Backpropagation
- Cross-Entropy Loss
- Gradient descent
- Mini-batch training
- Learning rate scheduling
- Autoregressive sampling

---

## Dataset

The model is trained on a list of names (`names.txt`).

Each training example consists of:

- A context of **3 previous characters**
- The target next character

Special start (`.`) and end (`.`) tokens are used to represent word boundaries.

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

## Workflow

1. Load the dataset
2. Build the character vocabulary
3. Create context-target training pairs
4. Learn character embeddings
5. Train the MLP using mini-batches
6. Optimize using backpropagation
7. Generate new names by sampling one character at a time

---

## Tech Stack

- Python
- PyTorch
- Matplotlib
- Jupyter Notebook

---

## Learning Purpose

This project demonstrates how a simple feedforward neural network can be used for character-level language modeling. It introduces distributed character representations (embeddings), nonlinear transformations, and gradient-based optimization, providing a foundation for understanding more advanced neural language models.
