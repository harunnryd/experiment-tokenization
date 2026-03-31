# Tokenization Experiments 🧪

This project contains simple implementations of various tokenization algorithms commonly used in Natural Language Processing (NLP). Tokenization is the process of breaking down text into smaller units called "tokens" so they can be processed by machine learning models.

## Available Algorithms

### 1. Word Tokenizer (`word_tokenizer.py`)

Tokenization based on whole words. It splits sentences based on whitespace and punctuation.

- **Pros**: Easy to understand, preserves the full semantic meaning of words.
- **Cons**: Suffers from Out-of-Vocabulary (OOV) issues if a word wasn't in the training data, and the vocabulary size can become extremely large.

### 2. Char Tokenizer (`char_tokenizer.py`)

Tokenization based on individual characters. Every letter or symbol is treated as a single token.

- **Pros**: Very small vocabulary, virtually no OOV issues (as long as the character exists in the alphabet).
- **Cons**: Individual tokens lack semantic meaning, and sequence lengths become very long.

### 3. Byte Pair Encoding (BPE) (`bpe_tokenizer.py`)

A subword tokenization algorithm used by modern models like GPT. BPE iteratively merges the most frequent pairs of characters/tokens into new tokens.

- **Pros**: Handles OOV well (can break new words into known sub-units), maintains an efficient vocabulary size.
- **Cons**: More complex to implement compared to word or character tokenizers.

## Usage

Each file can be run independently to see a demonstration of how it works:

```bash
# Run Word Tokenizer
python word_tokenizer.py

# Run Char Tokenizer
python char_tokenizer.py

# Run BPE Tokenizer
python bpe_tokenizer.py
```

## BPE Output Example

The BPE algorithm will display the "merging" process during training:

```text
initial vocab size: 15
merge 1: ('e', 'n') -> 'en'
merge 2: ('m', 'e') -> 'me'
merge 3: ('r', 'i') -> 'ri'
...
```

## Requirements

- Python 3.10+
- No external libraries required (uses built-in Python modules like `re` and `collections`).
