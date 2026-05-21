# AI + Monte Carlo Hybrid Protein Folding Simulation

This project combines physics-based Monte Carlo simulation with Machine Learning to model and predict protein energy states. It demonstrates how AI can enhance scientific simulation systems by learning patterns from physically generated data.

---

## Project Overview

A simplified protein is represented as a chain of particles in 2D space. The system simulates folding using Monte Carlo optimization and generates data that is used to train a machine learning model.

The ML model learns to predict the energy of protein configurations and is then used alongside the simulation to compare predicted vs actual energy values in real time.

---

## Key Concepts

- Protein folding as a particle-based system  
- Monte Carlo stochastic optimization  
- Energy minimization and exploration  
- Supervised machine learning regression  
- Hybrid AI + physics simulation system  

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/ai-mc-protein.git
cd ai-mc-protein
```

---

## Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```
---

## Install dependencies

```bash
pip install numpy pandas matplotlib scikit-learn joblib
```
---

## How to run

Generate Dataset 

```bash
python run_simulation.py
```
Train machine learning model

```bash
python -m ml.train
```
Run hybrid AI simulation

```bash
python hybrid_simulation.py
```
---

## How it works

Monte Carlo simulation randomly perturbs the protein structure and explores lower-energy states. Each configuration is flattened into a feature vector and stored with its corresponding energy value.

A Random Forest regression model is trained to learn the mapping:

Protein Structure → Energy

During simulation, the model predicts energy in real time and compares it with actual physics-based energy.

---

## Research relevance

This project is relevant to:

* Computational biology
* Energy landscape modeling
* Scientific machine learning (SciML)
* Monte Carlo methods in physics
* AI + physics hybrid systems

It demonstrates integration of simulation and machine learning for scientific computing.

---

## Future Improvements

* Replace Random Forest with PyTorch neural networks
* Improve energy function realism
* Add visualization of protein folding
* Use reinforcement learning for optimization
* Extend to 3D protein folding
* Use Graph Neural Networks (GNNs)

---

## Author

Sahithi


