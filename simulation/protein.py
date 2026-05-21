import numpy as np

class Protein:
    def __init__(self, length=12):
        self.length = length
        self.positions = np.array([[i, 0] for i in range(length)], dtype=float)

    def energy(self):
        e = 0
        for i in range(self.length):
            for j in range(i + 2, self.length):
                dist = np.linalg.norm(self.positions[i] - self.positions[j])
                if dist < 2:
                    e += 1 / (dist + 1e-6)
        return e

    def move(self):
        idx = np.random.randint(1, self.length - 1)
        old = self.positions[idx].copy()
        self.positions[idx] += np.random.uniform(-1, 1, 2)
        return idx, old

    def restore(self, idx, old):
        self.positions[idx] = old