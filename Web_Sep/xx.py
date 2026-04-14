import pickle
import sys
import keras

class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'keras.src.saving.pickle_utils':
            module = 'keras.saving.pickle_utils'
        return super().find_class(module, name)

with open('Sepsis_NN.pkl', 'rb') as f:
    model = CustomUnpickler(f).load()