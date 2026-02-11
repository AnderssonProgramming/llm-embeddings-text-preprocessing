# LLM Text Preprocessing Foundations (Embeddings)

Implementation of text preprocessing and embeddings for Large Language Models following Chapter 2 of "Build a Large Language Model (From Scratch)" by Sebastian Raschka.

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

This project explores:
- **Tokenization**: Breaking text into meaningful units (tokens)
- **Vocabulary building**: Creating mappings between tokens and integers
- **Embedding layers**: Learning dense vector representations
- **Sliding window approach**: Creating training samples with configurable overlap

### Why Embeddings Matter for LLMs and Agentic Systems

Embeddings encode meaning by mapping discrete tokens into continuous vector spaces where semantic relationships are preserved. Words with similar meanings cluster together, and vector arithmetic can capture analogies (e.g., king - man + woman ≈ queen).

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
└── the-verdict.txt          # Sample text for tokenization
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

### Why Overlap is Useful

When `stride < max_length`, samples overlap. This is beneficial because:
- **More training data**: Generates more samples from the same text
- **Better context learning**: The model sees tokens in multiple contexts
- **Smoother transitions**: Reduces boundary effects in sequence learning

## Grading Criteria

| Criterion | Points | Description |
|-----------|--------|-------------|
| **Notebook runs cleanly** | 10 pts | All cells execute without errors with outputs |
| **Clear personal explanations** | 25 pts | Quality markdown explanations of each major step |
| **Experiment & understanding** | 15 pts | Sliding window experiment with analysis |
| **Total** | **50 pts** | |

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