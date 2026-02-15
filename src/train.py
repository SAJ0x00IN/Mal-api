import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from preprocess import load_and_preprocess

# 1. Load and Split Data
MAX_LEN = 500
X, y, tokenizer, le = load_and_preprocess(max_len=MAX_LEN)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Calculate Class Weights for imbalance
weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights_dict = dict(enumerate(weights))

# 3. Build CNN-BiLSTM Hybrid Model
def build_hybrid_model(vocab_size, num_classes):
    model = tf.keras.Sequential([
        layers.Embedding(input_dim=vocab_size, output_dim=128, input_length=MAX_LEN),
        layers.SpatialDropout1D(0.3),
        
        # CNN layer to find local motifs
        layers.Conv1D(filters=64, kernel_size=3, activation='relu'),
        layers.MaxPooling1D(pool_size=2),
        
        # Bi-LSTM to analyze temporal dependencies
        layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
        layers.GlobalAveragePooling1D(),
        
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

vocab_size = len(tokenizer.word_index) + 1
num_classes = len(le.classes_)
model = build_hybrid_model(vocab_size, num_classes)

# 4. Training with Early Stopping and LR Reduction
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)
]

print("🚀 Starting Hybrid Model Training...")
model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=32,
    class_weight=class_weights_dict,
    callbacks=callbacks
)

model.save('models/malware_model.h5')
print("✅ High-Accuracy Hybrid Model saved to models/malware_model.h5")