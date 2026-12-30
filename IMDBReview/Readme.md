# IMDB Movie Review Sentiment Analysis using BiLSTM

A binary sentiment classification project built with TensorFlow and Keras. This project uses a stacked Bidirectional LSTM network to classify IMDB movie reviews as positive or negative.

## Project Overview

The model learns word representations from movie reviews and processes contextual information in both directions using Bidirectional LSTM layers.

### Sentiment Classes

- **0:** Negative Review
- **1:** Positive Review

## Dataset

The project uses the `imdb_reviews` dataset from TensorFlow Datasets.

| Attribute | Value |
|---|---|
| Training Samples | 25,000 |
| Testing Samples | 25,000 |
| Total Samples | 50,000 |
| Classification Type | Binary Classification |
| Number of Classes | 2 |

## Model Architecture

```text
Input Movie Review
        ↓
TextVectorization
        ↓
Embedding Layer (64)
        ↓
Bidirectional LSTM (64)
        ↓
Bidirectional LSTM (32)
        ↓
Dense Layer (64, ReLU)
        ↓
Output Layer (1, Logit)
        ↓
Sigmoid
        ↓
Positive / Negative
```

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Vocabulary Size | 10,000 |
| Embedding Dimension | 64 |
| Batch Size | 32 |
| Shuffle Buffer | 10,000 |
| Epochs | 5 |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Activation Function | ReLU |
| Evaluation Metric | Accuracy |

## Project Workflow

1. Load the IMDB movie review dataset.
2. Shuffle and batch the training data.
3. Convert text into numerical tokens.
4. Generate trainable word embeddings.
5. Build the stacked Bidirectional LSTM model.
6. Train the model.
7. Visualize accuracy and loss.
8. Predict sentiment for new movie reviews.

## Technologies Used

- Python
- TensorFlow
- Keras
- TensorFlow Datasets
- NumPy
- Matplotlib
- Jupyter Notebook

## Project Structure

```text
IMDB-Sentiment-Analysis/
│
├── imdbdatasetreviewrnn.ipynb
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd IMDB-Sentiment-Analysis
```

### 2. Install Dependencies

```bash
pip install tensorflow tensorflow-datasets numpy matplotlib jupyter
```

### 3. Run the Notebook

```bash
jupyter notebook imdbdatasetreviewrnn.ipynb
```

## Model Prediction

```python
import tensorflow as tf

sample_text = "The movie was excellent. I really enjoyed it."

sample_text_tensor = tf.constant([sample_text], dtype=tf.string)

logits = model.predict(sample_text_tensor)

probability = tf.sigmoid(logits).numpy()[0, 0]

print("Positive Probability:", probability)

if probability > 0.5:
    print("Positive Review")
else:
    print("Negative Review")
```

## Evaluation

The model performance is evaluated using:

- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss

### Important Note

The model produces raw logits. The sigmoid function is applied during inference to convert logits into probabilities.

## Future Improvements

- Use a separate validation dataset.
- Add Dropout and Regularization.
- Implement GRU and Simple RNN baselines.
- Compare different embedding dimensions.
- Add Precision, Recall and F1-score.
- Generate a Confusion Matrix.
- Experiment with pretrained word embeddings.
- Deploy the model using Streamlit.

## Learning Outcomes

- Natural Language Processing (NLP)
- Text Vectorization
- Word Embedding
- Recurrent Neural Networks (RNN)
- Long Short-Term Memory (LSTM)
- Bidirectional LSTM
- Deep Learning Model Training
- Binary Sentiment Classification

## Author

**Shimanto Kumar Shaha**

- Computer Science and Engineering
- CUET
- GitHub: [Shimantoshaha01](https://github.com/Shimantoshaha01)

---

If you find this project useful, consider giving it a star.
