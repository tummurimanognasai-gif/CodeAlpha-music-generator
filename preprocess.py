import glob
import numpy as np
from music21 import converter, instrument, note, chord
import os

notes = []

print("Scanning MIDI files...")

for file in glob.glob("dataset/midi_files/*.midi"):
    print("Parsing:", file)
    midi = converter.parse(file)

    parts = instrument.partitionByInstrument(midi)

    if parts:  # file has instrument parts
        notes_to_parse = parts.parts[0].recurse()
    else:
        notes_to_parse = midi.flat.notes

    for element in notes_to_parse:
        if isinstance(element, note.Note):
            notes.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

print("Total Notes Extracted:", len(notes))

# ---- Create Vocabulary ----
pitchnames = sorted(set(notes))
n_vocab = len(pitchnames)

print("Vocabulary Size:", n_vocab)

note_to_int = dict((note, number) for number, note in enumerate(pitchnames))

# ---- Create Training Sequences ----
sequence_length = 100
network_input = []
network_output = []

for i in range(0, len(notes) - sequence_length):
    sequence_in = notes[i:i + sequence_length]
    sequence_out = notes[i + sequence_length]

    network_input.append([note_to_int[char] for char in sequence_in])
    network_output.append(note_to_int[sequence_out])

n_patterns = len(network_input)

print("Total Training Sequences:", n_patterns)

network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
network_input = network_input / float(n_vocab)

network_output = np.array(network_output)

# ---- Save Everything ----
np.save("network_input.npy", network_input)
np.save("network_output.npy", network_output)
np.save("pitchnames.npy", pitchnames)

print("Preprocessing Complete ✅")
