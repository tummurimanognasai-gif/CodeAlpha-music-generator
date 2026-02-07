import numpy as np
from tensorflow.keras.models import load_model
from music21 import stream, note, chord
import random

SEQUENCE_LENGTH = 100

# Load model
model = load_model("best_model.h5")

# Load data
network_input = np.load("network_input.npy")
pitchnames = np.load("pitchnames.npy")

n_vocab = len(pitchnames)

# Create reverse mapping
int_to_note = {number: note for number, note in enumerate(pitchnames)}

# Pick random starting point
start = random.randint(0, len(network_input)-1)
pattern = network_input[start]

prediction_output = []

# Generate 200 notes
for note_index in range(200):

    prediction_input = np.reshape(pattern, (1, SEQUENCE_LENGTH, 1))
    prediction_input = prediction_input / float(n_vocab)

    prediction = model.predict(prediction_input, verbose=0)

    index = np.argmax(prediction)
    result = int_to_note[index]
    prediction_output.append(result)

    pattern = np.append(pattern[1:], [[index]], axis=0)

# Convert to MIDI
offset = 0
output_notes = []

for pattern in prediction_output:

    if ('.' in pattern) or pattern.isdigit():
        notes_in_chord = pattern.split('.')
        notes = []
        for current_note in notes_in_chord:
            new_note = note.Note(int(current_note))
            new_note.offset = offset
            notes.append(new_note)
        new_chord = chord.Chord(notes)
        output_notes.append(new_chord)
    else:
        new_note = note.Note(pattern)
        new_note.offset = offset
        output_notes.append(new_note)

    offset += 0.5

midi_stream = stream.Stream(output_notes)
midi_stream.write('midi', fp='output.mid')

print("Music Generated Successfully 🎵")
