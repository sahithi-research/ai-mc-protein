import numpy as np
import pandas as pd
from simulation.protein import Protein
from simulation.monte_carlo import MonteCarlo
import os

protein = Protein(length=10)
mc = MonteCarlo(protein)

data = []

for i in range(500):
    state, energy, accepted = mc.run_step()
    data.append(list(state) + [energy])

df = pd.DataFrame(data)
os.makedirs("data", exist_ok=True)
df.to_csv("data/dataset.csv", index=False)

print("Dataset created!")