# Final_Project

## Overview

This project provides sentiment analysis on text data using LSTM-based models, including attention mechanisms. It is designed for experimentation and evaluation on the TweetEval dataset, with pre-trained models and utilities for prediction and analysis.

## Folder Structure

- `dataset.py` — Data loading and preprocessing utilities
- `main.py` — Main training and evaluation script
- `test.py` — Testing and evaluation script
- `models/` — Model definitions (LSTM, Attention LSTM)
- `predictions/` — Output prediction files (CSV)
- `tweeteval/` — TweetEval dataset files (train, val, test)
- `utils/` — Utility functions (metrics, callbacks)
- `vocab/` — Vocabulary files for different dataset variants

## Requirements

- Python 3.10+
- PyTorch
- NumPy
- Matplotlib
- Plotly
- Streamlit

Install dependencies with:
```bash
pip install -r requirements.txt
```

## Usage

### Training and Evaluation
Run training or evaluation scripts from the command line:
```bash
python main.py
python test.py
```

### Streamlit App
To launch the interactive sentiment analysis app:
```bash
streamlit run ../app.py
```

## Pre-trained Models
Pre-trained model weights are available in the `best_run/` directory. Update the model path in the Streamlit app sidebar to use different models.

## Dataset
The TweetEval dataset files are located in the `tweeteval/` folder. Vocabularies for each variant are in the `vocab/` folder.

## License
This project is for educational purposes only.