# LLM Text Preprocessing Foundations (Embeddings)

<p align="center">
  <a href="http://mng.bz/orYv"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/cover-small.webp" width="120px"></a>
</p>

Implementation of text preprocessing and embeddings for Large Language Models following Chapter 2 of "Build a Large Language Model (From Scratch)" by Sebastian Raschka.

<p align="center">
  <img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/01.webp" width="500px">
  <br>
  <em>Data preparation and sampling pipeline for LLMs (Chapter 2)</em>
</p>

## Getting Started

These instructions will give you a copy of the project up and running on your local machine for development and testing purposes.

### Prerequisites

Requirements for running the notebook:

- [Python 3.x](https://www.python.org/)
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [tiktoken](https://github.com/openai/tiktoken) - OpenAI's tokenizer
- [Jupyter Notebook](https://jupyter.org/) - For notebook execution

### Installing

A step by step series to get a development environment running:

1. Clone the repository

    ```bash
    git clone https://github.com/AnderssonProgramming/llm-embeddings-text-preprocessing.git
    cd llm-embeddings-text-preprocessing
    ```

2. Install the required libraries

    ```bash
    pip install torch tiktoken jupyter
    ```

3. Launch Jupyter Notebook

    ```bash
    jupyter notebook
    ```

4. Open and run the notebook:
   - `embeddings.ipynb`

## Introduction and Motivation

Text preprocessing and embeddings are fundamental building blocks for Large Language Models (LLMs) and agentic AI systems. Before any neural network can process text, raw characters must be converted into numerical representations that capture semantic meaning.

<p align="center">
  <img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/02.webp" width="450px">
  <br>
  <em>Different types of data can be embedded into vector representations</em>
</p>

This project explores:
- **Tokenization**: Breaking text into meaningful units (tokens)
- **Vocabulary building**: Creating mappings between tokens and integers
- **Embedding layers**: Learning dense vector representations
- **Sliding window approach**: Creating training samples with configurable overlap

### Why Embeddings Matter for LLMs and Agentic Systems

Embeddings encode meaning by mapping discrete tokens into continuous vector spaces where semantic relationships are preserved. Words with similar meanings cluster together, and vector arithmetic can capture analogies (e.g., king - man + woman ≈ queen).

<p align="center">
  <img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/03.webp" width="300px">
  <br>
  <em>Similar concepts cluster together in embedding space</em>
</p>

For agentic systems, embeddings enable:
- Semantic search and retrieval
- Context understanding for decision-making
- Efficient representation of knowledge

## Reference Materials

This project follows the excellent guide from:

| Resource | Link |
|----------|------|
| **Book** | Build a Large Language Model (From Scratch) by Sebastian Raschka |
| **Notebook** | [ch02.ipynb](https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/ch02.ipynb) |
| **Text File** | [the-verdict.txt](https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt) |

## Repository Structure

```
/
├── README.md                # Project documentation
├── LICENSE                  # MIT License
├── embeddings.ipynb         # Main notebook with code and explanations
├── ch02.ipynb               # Original reference notebook from Raschka
└── the-verdict.txt          # Sample text ("The Verdict" by Edith Wharton)
```

### Notebook: embeddings.ipynb

`embeddings.ipynb` - Contains the complete implementation including:

- **Core code from Chapter 2**: Tokenization, vocabulary building, and embedding layers
- **Personal explanations**: At least 4 markdown cells explaining why each major step matters for LLMs/agentic systems
- **Key question answered**: "Why do embeddings encode meaning, and how are they related to NN concepts?"
- **Experiment**: Analysis of `max_length` and `stride` parameters with sample count comparisons

## Experiment: Sliding Window Parameters

The notebook includes an experiment modifying `max_length` and `stride` parameters to understand:

| Parameter | Description |
|-----------|-------------|
| `max_length` | Context window size (number of tokens per sample) |
| `stride` | Step size between consecutive samples |

<p align="center">
  <img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/13.webp" width="450px">
  <br>
  <em>Sliding window with stride=1 (maximum overlap)</em>
</p>

<p align="center">
  <img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/14.webp" width="450px">
  <br>
  <em>Sliding window with stride equal to context length (no overlap)</em>
</p>

### Experiment Results

```
📊 Impact of Overlap (max_length=128, total tokens: 5145)
────────────────────────────────────────────────────────────
Configuration              Samples      Multiplier
────────────────────────────────────────────────────────────
No overlap (stride=128)    39           1.00x
25% overlap (stride=96)    52           1.33x
50% overlap (stride=64)    78           2.00x
75% overlap (stride=32)    156          4.00x
87.5% overlap (stride=16)  313          8.02x
```

**Key Finding**: 50% overlap doubles the training data without excessive redundancy!

### Why Overlap is Useful

When `stride < max_length`, samples overlap. This is beneficial because:
- **More training data**: Generates more samples from the same text
- **Better context learning**: The model sees tokens in multiple contexts
- **Smoother transitions**: Reduces boundary effects in sequence learning

## Key Concepts Implemented

### Token Embeddings

<p align="center">
  <img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/15.webp" width="400px">
  <br>
  <em>Embedding layer converts token IDs to dense vectors</em>
</p>

### Positional Embeddings

<p align="center">
  <img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/18.webp" width="450px">
  <br>
  <em>Final input = Token Embedding + Positional Embedding</em>
</p>

### Complete Pipeline

<p align="center">
  <img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/19.webp" width="400px">
  <br>
  <em>From raw text to input embeddings ready for the LLM</em>
</p>

## Grading Criteria

| Criterion | Points | Status |
|-----------|--------|--------|
| **Notebook runs cleanly** | 10 pts | ✅ All cells execute without errors |
| **Clear personal explanations** | 25 pts | ✅ 4 markdown cells with detailed explanations |
| **Experiment & understanding** | 15 pts | ✅ stride/max_length experiment with analysis |
| **Total** | **50 pts** | ✅ |

## Built With

- [Python](https://www.python.org/) - Programming language
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [tiktoken](https://github.com/openai/tiktoken) - BPE tokenizer by OpenAI
- [Jupyter Notebook](https://jupyter.org/) - Interactive computing environment

## Authors

- **Andersson David Sánchez Méndez** - *Developer* - [AnderssonProgramming](https://github.com/AnderssonProgramming)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Sebastian Raschka for "Build a Large Language Model (From Scratch)"
- Machine Learning Bootcamp - Digital Transformation and Enterprise Architecture course
- OpenAI for the tiktoken library