# Lévy–HMM Regime Model for BTCUSD

This project explores **regime-switching volatility** in Bitcoin prices using a **Hidden Markov Model (HMM)**, combined with **Lévy-stable noise** to capture heavy-tailed behavior observed in crypto markets.

---

## ⚙️ Model Summary

| Component | Purpose |
|------------|----------|
| Hidden Markov Model | Identifies latent volatility regimes (calm / moderate / crisis) |
| Lévy-Stable Process | Simulates heavy-tailed, jump-like noise typical of crypto returns |
| Combined | Produces realistic volatility clustering & non-Gaussian return patterns |

---

## 📈 Key Idea

The model assumes:
\[
r_t = \sigma_{s_t} \cdot L_t
\]
where:
- \( s_t \) = hidden regime from the HMM  
- \( \sigma_{s_t} \) = volatility of that regime  
- \( L_t \) = Lévy-stable noise (α < 2 for fat tails)

This approach doesn’t predict direction — instead, it **captures the market’s volatility structure**.

---

## 🧪 Observations

Example output (varies per run):

