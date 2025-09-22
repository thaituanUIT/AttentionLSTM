import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import re
from models.lstm import LSTM
from dataset import load_vocab

# Helper functions
def preprocess_text(text, vocab, max_len=128):
    """Preprocess text to model input format"""
    # Basic cleaning
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    
    # Tokenize
    tokens = text.split()
    
    # Convert to indices and handle unknown words
    token_ids = []
    for token in tokens[:max_len]:
        if token in vocab:
            token_ids.append(vocab[token])
        else:
            token_ids.append(vocab['<UNK>'])
    
    # Pad if needed
    if len(token_ids) < max_len:
        token_ids = token_ids + [vocab['<PAD>']] * (max_len - len(token_ids))
    
    return torch.tensor(token_ids).unsqueeze(0)  # Add batch dimension

def predict_sentiment(model, text_input, vocab, max_len=128):
    """Get sentiment prediction from model"""
    model.eval()
    with torch.no_grad():
        input_tensor = preprocess_text(text_input, vocab, max_len)
        input_tensor = input_tensor.cuda()
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = torch.argmax(output, dim=1).item()
        
    return predicted_class, probabilities.cpu().numpy()[0]

def visualize_attention(model, text_input, vocab, max_len=128):
    """Visualize attention weights if model uses attention"""
    if not hasattr(model, 'use_attention') or not model.use_attention:
        return None
        
    model.eval()
    with torch.no_grad():
        input_tensor = preprocess_text(text_input, vocab, max_len)
        input_tensor = input_tensor.cuda()
        _ = model(input_tensor)
        
        # Extract attention weights
        if hasattr(model, 'last_attention_weights'):
            # Get weights and tokens
            tokens = text_input.lower().split()[:max_len]
            weights = model.last_attention_weights[0].cpu().numpy()
            
            # For self-attention, we'll use mean across heads
            if len(weights.shape) > 2:
                weights = weights.mean(axis=0)
                
            # Only use weights for actual tokens (not padding)
            weights = weights[:len(tokens), :len(tokens)]
            
            # Create heatmap
            fig = px.imshow(
                weights,
                labels=dict(x="Token Position", y="Token Position", color="Attention Weight"),
                x=tokens,
                y=tokens,
                title="Self-Attention Visualization"
            )
            return fig
    
    return None

# Load model and vocabulary
@st.cache_resource
def load_model_and_vocab(model_path, vocab_path):
    vocab = load_vocab(vocab_path)
    id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}
    
    model = LSTM(
        kmax_pooling=3,
        hidden_size=256,
        num_layers=2,
        num_classes=3,
        linear_hidden_size=128,
        embedding_path=None,  # No need to load embeddings for inference
        embedding_dim=100,
        vocab=vocab,
        use_attention=True,
        pooling=None,
        type_='attention'
    )
    model.load(model_path)
    return model, vocab, id2label

# Main Streamlit app
def main():
    st.title("Sentiment Analysis with LSTM")
    st.write("Enter text to analyze its sentiment.")
    
    # Sidebar for model configuration
    st.sidebar.header("Model Configuration")
    model_path = st.sidebar.text_input(
        "Model Path", 
        "best_run/LSTM_attention_advanced.pth"
    )
    vocab_path = st.sidebar.text_input(
        "Vocabulary Path", 
        "vocab/advanced_vocab.txt"
    )
    
    try:
        model, vocab, id2label = load_model_and_vocab(model_path, vocab_path)
        st.sidebar.success("Model loaded successfully!")
    except Exception as e:
        st.sidebar.error(f"Error loading model: {str(e)}")
        st.stop()
    
    # Text input
    text_input = st.text_area(
        "Input Text",
        "This movie was fantastic! I really enjoyed the plot and the characters.",
        height=100
    )
    
    # Sample examples
    st.subheader("Or try one of these examples:")
    examples = [
        "I absolutely loved this product! It exceeded all my expectations.",
        "The service was okay, nothing special but got the job done.",
        "Terrible experience! The customer support was rude and unhelpful."
    ]
    
    for i, example in enumerate(examples):
        if st.button(f"Example {i+1}", key=f"example_{i}"):
            text_input = example
            st.session_state.text_input = example
    
    # Make prediction when button is clicked
    if st.button("Analyze Sentiment") or 'text_input' in st.session_state:
        if 'text_input' in st.session_state:
            text_input = st.session_state.text_input
            st.session_state.pop('text_input')
            
        with st.spinner("Analyzing..."):
            # Get prediction
            predicted_class, probabilities = predict_sentiment(model, text_input, vocab)
            
            # Display results
            sentiment = id2label[predicted_class]
            st.header(f"Sentiment: {sentiment}")
            
            # Display probabilities
            st.subheader("Confidence Scores")
            probs_df = {label: float(probabilities[i]) for i, label in id2label.items()}
            
            # Create bar chart
            fig = px.bar(
                x=list(probs_df.keys()),
                y=list(probs_df.values()),
                labels={'x': 'Sentiment', 'y': 'Probability'},
                color=list(probs_df.keys()),
                title='Sentiment Probabilities'
            )
            st.plotly_chart(fig)
            
            # Visualize attention if available
            st.subheader("Attention Visualization")
            attn_fig = visualize_attention(model, text_input, vocab)
            if attn_fig:
                st.plotly_chart(attn_fig)
            else:
                st.write("Attention visualization not available for this model configuration.")

if __name__ == "__main__":
    main()