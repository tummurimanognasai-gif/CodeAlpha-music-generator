import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

# Load preprocessed data
network_input = np.load("network_input.npy")
network_output = np.load("network_output.npy")

# Vocabulary size (IMPORTANT FIX)
n_vocab = len(set(network_output))

print("Vocabulary Size:", n_vocab)

# One-hot encode output
network_output = to_categorical(network_output, num_classes=n_vocab)

# Build Model
model = Sequential()
model.add(LSTM(256, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(256))
model.add(Dropout(0.3))
model.add(Dense(n_vocab, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam')

# Save best model
checkpoint = ModelCheckpoint(
    "best_model.h5",
    monitor='loss',
    verbose=1,
    save_best_only=True,
    mode='min'
)

print("Starting Training...")

model.fit(network_input, network_output,
          epochs=5,
          batch_size=64,
          callbacks=[checkpoint])

print("Training Complete ✅")
