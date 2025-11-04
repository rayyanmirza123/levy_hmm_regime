"""
Levy-HMM BTCUSD Regime Analysis
-------------------------------
Author: [Your Name]
Date: [YYYY-MM-DD]

Description:
This script models Bitcoin (BTC-USD) returns using a Hidden Markov Model (HMM)
with Gaussian emissions, while introducing Lévy-stable noise to simulate 
heavy-tailed return behavior.

Key idea:
    - The HMM captures volatility regimes (calm, moderate, crisis)
    - The Lévy process injects jump risk / fat tails
    - Together they approximate real crypto return distributions

Dependencies:
    pip install numpy pandas yfinance matplotlib hmmlearn scipy
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM
from scipy.stats import levy_stable

# -----------------------------
# 1. Fetch historical BTC data
# -----------------------------
data = yf.download("BTC-USD", start="2020-01-01", end="2025-01-01")
data['Return'] = np.log(data['Close']).diff().dropna()
returns = data['Return'].dropna().values.reshape(-1, 1)

# -----------------------------
# 2. Fit a 3-state HMM
# -----------------------------
model = GaussianHMM(n_components=3, covariance_type="diag", n_iter=1000, random_state=42)
model.fit(returns)
hidden_states = model.predict(returns)

# -----------------------------
# 3. Inspect regime statistics
# -----------------------------
for i in range(model.n_components):
    mask = hidden_states == i
    mean = returns[mask].mean()
    std = returns[mask].std()
    print(f"State {i}: mean={mean:.6f}, std={std:.6f}, freq={mask.mean():.2%}")

# -----------------------------
# 4. Add Lévy-stable noise simulation
# -----------------------------
alpha = 1.5  # stability (1<α≤2; smaller → heavier tails)
beta = 0     # symmetry
scale = np.std(returns)
levy_noise = levy_stable.rvs(alpha, beta, size=len(returns), scale=scale, random_state=42)

# Cap extremes (avoids infinite variance)
levy_noise = np.clip(levy_noise, -0.3, 0.3)

# Regime-volatility scaling
vols = np.array([returns[hidden_states == i].std() for i in range(3)])
sim_returns = np.zeros_like(returns.flatten())
for t in range(len(sim_returns)):
    s = hidden_states[t]
    sim_returns[t] = vols[s] * levy_noise[t]

# -----------------------------
# 5. Visualization
# -----------------------------
plt.figure(figsize=(12, 6))
plt.plot(data.index[1:], np.cumsum(returns[1:]), label="Actual log-returns (cum)")
plt.plot(data.index[1:], np.cumsum(sim_returns[1:]), label="Simulated Lévy-HMM (cum)")
plt.title("Lévy–HMM BTCUSD Regime Simulation")
plt.xlabel("Date")
plt.ylabel("Cumulative Return (log-scale)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# 6. Regime visualization
# -----------------------------
plt.figure(figsize=(12, 5))
colors = ['tab:blue', 'tab:orange', 'tab:green']
for i, color in enumerate(colors):
    plt.plot(data.index[1:][hidden_states == i],
             returns[1:][hidden_states == i],
             '.', color=color, label=f"State {i}")
plt.title("BTCUSD Hidden Markov Regimes (Returns)")
plt.xlabel("Date")
plt.ylabel("Log Return")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
