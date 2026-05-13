import pandas as pd
import os
from cent_nn import CentroidNeuralNetwork

def run_lab_test():
    file_path = os.path.join('data', 'unbalance2.txt')
    
    if not os.path.exists(file_path):
        print(f"Помилка: Файл {file_path} не знайдено.")
        return

    data = pd.read_csv(file_path, sep=r'\s+', header=None).values
    
    model = CentroidNeuralNetwork(M=8, epsilon=0.01)
    model.fit(data)

if __name__ == "__main__":
    run_lab_test()