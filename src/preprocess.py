import pandas as pd
import numpy as np
import pickle
import os
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder

def compress_sequence(sequence):
    """Removes excessive repetitive API calls to highlight actual behavior."""
    words = str(sequence).split()
    if not words: return ""
    compressed = [words[0]]
    for i in range(1, len(words)):
        if words[i] != words[i-1]:
            compressed.append(words[i])
    return " ".join(compressed)

def load_and_preprocess(data_path='data/all_analysis_data.txt', labels_path='data/labels.csv', max_len=500):
    if not os.path.exists('models'): os.makedirs('models')

    # 1. Load Sequences and apply compression
    print("Loading sequences...")
    with open(data_path, 'r') as f:
        raw_sequences = f.readlines()
    
    print("Compressing sequences to remove noise...")
    compressed_sequences = [compress_sequence(seq) for seq in raw_sequences]
    
    # 2. Load Labels
    labels_df = pd.read_csv(labels_path, header=None, names=['family'])
    
    # 3. Tokenize
    tokenizer = Tokenizer(filters='', lower=True)
    tokenizer.fit_on_texts(compressed_sequences)
    
    X_seq = tokenizer.texts_to_sequences(compressed_sequences)
    X = pad_sequences(X_seq, maxlen=max_len, padding='post')
    
    # 4. Encode labels
    le = LabelEncoder()
    y = le.fit_transform(labels_df['family'])
    
    # Save objects for the Streamlit app
    with open('models/tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle)
    with open('models/label_encoder.pickle', 'wb') as handle:
        pickle.dump(le, handle)
        
    return X, y, tokenizer, le

if __name__ == "__main__":
    X, y, _, _ = load_and_preprocess()
    print(f"✅ Dataset Ready: {X.shape[0]} samples processed.")