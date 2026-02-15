# HybridSentinet: Enhanced Hybrid CNN-BiLSTM-Attention Network for Sentiment Analysis

## Project Overview

**HybridSentinet** is a novel deep learning architecture that combines Convolutional Neural Networks (CNN), Bidirectional Long Short-Term Memory (BiLSTM), and Multi-Head Self-Attention for sentiment analysis on the IMDB Movie Review dataset.

### Key Contributions
1. **Multi-Scale CNN** with kernel sizes 3 and 5 for capturing diverse n-gram patterns
2. **Bidirectional LSTM** for sequential context in both directions
3. **Multi-Head Self-Attention** (4 heads) for focusing on sentiment-critical tokens
4. **Dual Pooling Strategy** (Average + Max) for robust feature aggregation
5. **Residual Connections** and Layer Normalization for stable training

## Architecture

```
Input Text
    │
    ▼
┌─────────────────────┐
│  Word Embedding      │  (20000 vocab × 128 dim)
│  + SpatialDropout1D  │
└─────────┬───────────┘
          │
    ┌─────┴─────┐
    ▼           ▼
┌────────┐ ┌────────┐
│Conv1D  │ │Conv1D  │     Multi-Scale CNN
│ k=3    │ │ k=5    │     (captures trigrams & 5-grams)
│BatchNorm│ │BatchNorm│
│ ReLU   │ │ ReLU   │
└───┬────┘ └───┬────┘
    └─────┬─────┘
          │ Concatenate
          ▼
┌─────────────────────┐
│  BiLSTM (64 units)  │  Bidirectional context
│  return_sequences   │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Multi-Head Self-   │  4 attention heads
│  Attention          │  Scaled dot-product
└─────────┬───────────┘
          │
          │ + Residual + LayerNorm
          │
    ┌─────┴─────┐
    ▼           ▼
┌────────┐ ┌────────┐
│GlobalAvg│ │GlobalMax│   Dual Pooling
│ Pool   │ │ Pool   │
└───┬────┘ └───┬────┘
    └─────┬─────┘
          │ Concatenate
          ▼
┌─────────────────────┐
│ Dense(128) + BN     │
│ Dense(64)           │
│ Dense(1, sigmoid)   │  Binary Classification
└─────────────────────┘
```

## Project Structure

```
HybridSentinet/
├── config.py              # Configuration & hyperparameters
├── data_preprocessing.py  # Data loading, cleaning, tokenization
├── models.py              # All model architectures (6 models)
├── train.py               # Training pipeline with callbacks
├── evaluate.py            # Evaluation metrics & comparison
├── visualize.py           # Publication-quality visualizations
├── case_study.py          # Case study analysis module
├── main.py                # Main execution script
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── data/                  # Downloaded dataset (auto-created)
├── results/               # Evaluation results & tables
├── figures/               # Generated visualizations
└── saved_models/          # Trained model weights
```

## GitHub Submission (Internship)

This repository is configured to keep the files that prove your work and results.

### Kept on GitHub
- Source code files (`*.py`)
- `README.md` and `requirements.txt`
- `results/` (CSV logs, evaluation JSON, comparison tables)
- `figures/` (plots used in report/presentation)

### Excluded from GitHub
- `data/` raw/downloaded dataset files
- `saved_models/` trained model weight files (`*.keras`, `*.h5`)

If you need to share model weights, use Git LFS or provide a cloud link in your report.

## Models Compared

| # | Model | Description |
|---|-------|-------------|
| 1 | Simple LSTM | Baseline unidirectional LSTM |
| 2 | BiLSTM | Bidirectional LSTM |
| 3 | TextCNN | CNN with multi-scale kernels (Kim, 2014) |
| 4 | CNN-LSTM | Hybrid CNN + LSTM |
| 5 | CNN-BiLSTM | Hybrid CNN + Bidirectional LSTM |
| 6 | **HybridSentinet** | **Proposed: CNN + BiLSTM + Multi-Head Attention** |

## Dataset

- **IMDB Movie Reviews**: 50,000 reviews (25K train + 25K test)
- **Classes**: Binary (Positive / Negative)
- **Balanced**: Equal number of positive and negative reviews
- **Source**: TensorFlow/Keras built-in dataset

## Installation & Usage

### Prerequisites
- Python 3.8+
- TensorFlow 2.10+

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Full Pipeline
```bash
# Full training (all models, all visualizations)
python main.py

# Quick test run (3 epochs, fast mode)
python main.py --quick

# Custom epochs
python main.py --epochs 10

# Skip cross-validation
python main.py --skip-cv

# Train specific models only
python main.py --models "Simple LSTM" "HybridSentinet (Proposed)"
```

## Preprocessing Pipeline

1. **HTML Tag Removal** - BeautifulSoup parser
2. **Lowercase Conversion** - Uniform case
3. **URL & Email Removal** - Regex patterns
4. **Special Character Removal** - Keep alphabetic only
5. **Stopword Removal** - NLTK English stopwords
6. **Lemmatization** - WordNet lemmatizer
7. **Tokenization** - Keras Tokenizer (20K vocab)
8. **Sequence Padding** - Post-padding to 300 tokens

## Evaluation Metrics

- **Accuracy** - Overall correct predictions
- **Precision** - True positives / (True positives + False positives)
- **Recall** - True positives / (True positives + False negatives)
- **F1-Score** - Harmonic mean of Precision and Recall
- **ROC-AUC** - Area under ROC curve
- **MCC** - Matthews Correlation Coefficient
- **Cohen's Kappa** - Inter-rater agreement

## Generated Visualizations

1. Training convergence curves (loss & accuracy)
2. Confusion matrices (all models)
3. ROC-AUC curves (comparative)
4. Metric comparison bar charts
5. Radar chart (proposed vs best baseline)
6. Word clouds (positive/negative)
7. Data distribution plots
8. Training time comparison
9. Parameters vs accuracy (efficiency)
10. Error analysis plots

## Research Questions

- **RQ1**: Can a hybrid CNN-BiLSTM-Attention architecture outperform individual models?
- **RQ2**: What is the contribution of each component (CNN, BiLSTM, Attention)?
- **RQ3**: How does the model compare in accuracy vs computational cost?
- **RQ4**: What patterns does the attention mechanism learn for sentiment?

## Suggested Journals for Publication

### Q2 Journals (Priority)
1. **Journal of King Saud University - Computer and Information Sciences** (Elsevier) - Open Access
2. **PeerJ Computer Science** - Open Access, affordable APC
3. **Applied Soft Computing** (Elsevier) - IF ~8.7

### Q3 Journals
4. **International Journal of Machine Learning and Cybernetics** (Springer)
5. **Multimedia Tools and Applications** (Springer) - IF ~3.6

## Author
Kartik

## License
This project is developed for academic/research purposes as part of an internship assessment.
