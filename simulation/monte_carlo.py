import csv
import numpy as np

class MonteCarlo:
    def __init__(self, protein):
        self.protein = protein

    def run_step(self):
        old_energy = self.protein.energy()

        idx, old_pos = self.protein.move()
        new_energy = self.protein.energy()

        delta = new_energy - old_energy

        accept = False

        if delta < 0:
            accept = True
        else:
            if np.random.rand() < np.exp(-delta):
                accept = True

        if not accept:
            self.protein.restore(idx, old_pos)

        return self.protein.positions.flatten(), self.protein.energy(), accept