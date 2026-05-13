import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

class CentroidNeuralNetwork:
    def __init__(self, M=8, epsilon=0.01, max_epochs=200):
        self.M = M
        self.epsilon = epsilon
        self.max_epochs = max_epochs
        self.centroids = None
        self.N_j = None 

    def _update_weights(self, x, winner_idx, loser_idx, epoch):
        """Оновлення ваг (центроїдів) з урахуванням конкуренції."""
        self.N_j[winner_idx] += 1
        lr_winner = 1.0 / self.N_j[winner_idx]
        self.centroids[winner_idx] += lr_winner * (x - self.centroids[winner_idx])
        
        if epoch != 0 and loser_idx is not None:
            if self.N_j[loser_idx] > 1:
                lr_loser = 1.0 / (self.N_j[loser_idx] - 1)
                self.centroids[loser_idx] -= lr_loser * (x - self.centroids[loser_idx])
                self.N_j[loser_idx] -= 1

    def fit(self, data):
        n_samples, n_features = data.shape
        c = np.mean(data, axis=0)
        self.centroids = np.array([c + self.epsilon, c - self.epsilon])
        self.N_j = np.zeros(2)
        prev_winners = np.full(n_samples, -1)
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 10))
        axes_flat = axes.flatten()
        
        k = 2
        for step in range(self.M - 1): 
            print(f"Навчання для {k} кластерів...")
            
            for epoch in range(self.max_epochs):
                distances = np.linalg.norm(data - self.centroids[:, np.newaxis], axis=2)
                winners = np.argmin(distances, axis=0)
                
                changed = False
                for n in range(n_samples):
                    j = winners[n]
                    i = prev_winners[n]
                    if epoch == 0 or i != j:
                        loser_idx = i if (epoch != 0 and i != j) else None
                        self._update_weights(data[n], j, loser_idx, epoch)
                        changed = True
                
                prev_winners = winners.copy()
                if not changed: break
            
            ax = axes_flat[step]
            ax.scatter(data[:, 0], data[:, 1], c=winners, cmap='viridis', s=10, alpha=0.6)
            ax.scatter(self.centroids[:, 0], self.centroids[:, 1], c='red', marker='X', s=150, edgecolors='white')
            ax.set_title(f"Крок: {k} кластерів")
            
            errors = np.zeros(k)
            for i in range(k):
                mask = (winners == i)
                if np.any(mask):
                    errors[i] = np.sum(np.linalg.norm(data[mask] - self.centroids[i], axis=1)**2)
            
            idx_to_split = np.argmax(errors)
            new_c = self.centroids[idx_to_split] + self.epsilon
            self.centroids = np.vstack([self.centroids, new_c])
            self.N_j = np.append(self.N_j, 0)
            k += 1
            prev_winners = np.full(n_samples, -1)

        for i in range(step + 1, len(axes_flat)):
            axes_flat[i].axis('off')
            
        plt.tight_layout()
        plt.show() 

if __name__ == "__main__":
    file_path = os.path.join('data', 'unbalance2.txt')
    
    if os.path.exists(file_path):
        data = pd.read_csv(file_path, sep=r'\s+', header=None).values
        model = CentroidNeuralNetwork(M=8, epsilon=0.01)
        model.fit(data)
    else:
        print(f"Помилка: Файл {file_path} не знайдено.")