# Python file containing code examples from Session 06

# --------------------------------------------------------------------------------------------------------------------
# Snippet 1: Extracting company names using Regular Expressions
# --------------------------------------------------------------------------------------------------------------------
import re

# Pattern to identify words followed by 'Corporation'
pattern = r'([A-Za-z]+)\sCorporation'

# Sample sentence for testing
text = 'GlobalTech Corporation is expanding rapidly.'

# Find all matches based on the defined pattern
matches = re.findall(pattern, text)

# Display the extracted company name
print(matches)

# --------------------------------------------------------------------------------------------------------------------
# Snippet 2: Simple Named Entity Recognition using Regex
# --------------------------------------------------------------------------------------------------------------------
import re

# Sample sentence containing a person's name and location
text = 'Steve Jobs founded Apple. He was born in San Francisco.'

# Regex rule for identifying two consecutive capitalized words
rules = {
    'PERSON': r'([A-Z][a-z]+)\s([A-Z][a-z]+)'
}

# Apply the PERSON rule to the text
entities = re.findall(rules['PERSON'], text)

# Display detected entities
print('Identified entities:', entities)

# --------------------------------------------------------------------------------------------------------------------
# Snippet 3: Predicting Sequential Data using an LSTM Model
# --------------------------------------------------------------------------------------------------------------------
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Create sample sequential input data
X = np.array([
    [1, 2, 3],
    [2, 3, 4],
    [3, 4, 5],
    [4, 5, 6],
    [5, 6, 7]
])  # Input sequences

# Expected output values for each sequence
y = np.array([4, 5, 6, 7, 8])

# Reshape data into the format required by LSTM layers
X = X.reshape((X.shape[0], X.shape[1], 1))

# Build the LSTM neural network model
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(3, 1)))
model.add(Dense(1))  # Single output neuron

# Configure the model for training
model.compile(optimizer='adam', loss='mse')

# Train the model using the sample dataset
model.fit(X, y, epochs=100, verbose=0)

# Prepare new sequence data for prediction
test_input = np.array([6, 7, 8]).reshape((1, 3, 1))

# Generate prediction from the trained model
prediction = model.predict(test_input, verbose=0)

# Display predicted result
print("Predicted value:", prediction[0][0])

# --------------------------------------------------------------------------------------------------------------------
# Snippet 4: Evaluating Classification Performance
# --------------------------------------------------------------------------------------------------------------------
from sklearn.metrics import precision_score, recall_score, f1_score

# Actual classification labels
y_true = [0, 1, 1, 0, 1]

# Predicted classification labels
y_pred = [0, 1, 0, 0, 1]

# Compute evaluation metrics
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

# Display evaluation results
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

# Sample output from Google Colab
# Precision: 1.0
# Recall: 0.6666666666666666
# F1-score: 0.8

# --------------------------------------------------------------------------------------------------------------------
# Snippet 5: Linking Entities to Contextual Information
# --------------------------------------------------------------------------------------------------------------------
# List of identified technology-related entities
identified_entities = ['Python', 'TensorFlow', 'scikit-learn']

# Dictionary containing detailed information about each entity
context_info = {
    'Python': {
        'Type': 'Programming Language',
        'Application': 'General-purpose programming, including web development, data analysis, artificial intelligence',
        'Website': 'https://www.python.org/'
    },

    'TensorFlow': {
        'Type': 'Library',
        'Application': 'Machine Learning and Neural Network modeling',
        'Website': 'https://www.tensorflow.org/'
    },

    'scikit-learn': {
        'Type': 'Library',
        'Application': 'Machine Learning in Python, including classification, regression, clustering',
        'Website': 'https://scikit-learn.org/'
    }
}

# Match each identified entity with its contextual information
for entity in identified_entities:
    if entity in context_info:
        print(f'Entity: {entity}')

        # Print all details associated with the entity
        for key, value in context_info[entity].items():
            print(f'  {key}: {value}')

        print('\n')

# Sample output from Google Colab
"""
Entity: Python
  Type: Programming Language
  Application: General-purpose programming, including web development, data analysis, artificial intelligence
  Website: https://www.python.org/


Entity: TensorFlow
  Type: Library
  Application: Machine Learning and Neural Network modeling
  Website: https://www.tensorflow.org/


Entity: scikit-learn
  Type: Library
  Application: Machine Learning in Python, including classification, regression, clustering
  Website: https://scikit-learn.org/
"""

# --------------------------------------------------------------------------------------------------------------------
# Snippet 6: Visualizing Relationships Between Named Entities
# --------------------------------------------------------------------------------------------------------------------
import spacy
import networkx as nx
import matplotlib.pyplot as plt

# Load the English language model in spaCy
nlp = spacy.load('en_core_web_sm')

# Example sentence containing named entities
text = 'Apple was founded by Steve Jobs and Steve Wozniak in Cupertino, California.'

# Process the text and identify named entities
doc = nlp(text)

# Create an empty graph for visualization
G = nx.Graph()

# Loop through all detected entities
for ent in doc.ents:

    # Add each entity as a graph node
    G.add_node(ent.text, label=ent.label_)

    # Compare entities to create relationships
    for ent2 in doc.ents:

        # Create edges between different entities
        if ent != ent2:
            G.add_edge(ent.text, ent2.text)

# Set figure size for the graph visualization
plt.figure(figsize=(10, 8))

# Generate graph layout positions
pos = nx.spring_layout(G)

# Draw the entity relationship graph
nx.draw(
    G,
    pos,
    with_labels=True,
    node_size=3500,
    node_color='lightblue',
    font_size=10,
    font_weight='bold'
)

# Display the generated graph
plt.show()

# Result from Google Colab is displayed as a graph image