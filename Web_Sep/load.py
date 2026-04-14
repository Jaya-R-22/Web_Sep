import pickle

# Load the model from the file
with open('Sepsis_NN.pkl', 'rb') as file:
    model = pickle.load(file)