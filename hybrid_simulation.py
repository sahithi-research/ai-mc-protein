import numpy as np
import pandas as pd
import joblib

from simulation.protein import Protein
from simulation.monte_carlo import MonteCarlo
from ml.model import get_model

# Load dataset (only for initial training fallback if needed)
df = pd.read_csv("data/dataset.csv")

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Train model (simple version — same as yours)
model = get_model()
model.fit(X, y)

# OPTIONAL (better practice: use saved features if available)
feature_names = X.columns

protein = Protein(length=10)
mc = MonteCarlo(protein)

for step in range(200):

    # Flatten protein state
    state = protein.positions.flatten().reshape(1, -1)

    # IMPORTANT FIX: convert to DataFrame with feature names
    state_df = pd.DataFrame(state, columns=feature_names)

    # Prediction
    predicted_energy = model.predict(state_df)

    # Actual energy from simulation
    actual_energy = protein.energy()

    print(
        f"Step {step} | "
        f"Predicted: {predicted_energy[0]:.3f} | "
        f"Actual: {actual_energy:.3f}"
    )

    # Monte Carlo step
    mc.run_step()