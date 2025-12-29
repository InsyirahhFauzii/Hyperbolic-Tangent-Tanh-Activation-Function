import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Tanh Activation", layout="wide")

st.title("Hyperbolic Tangent (Tanh) Activation Function")
st.write(
    """
    This app visualizes the **Tanh** activation function, a scaled and shifted version of sigmoid  
    that outputs values between -1 and 1. Often used in hidden layers.
    """
)

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
st.sidebar.header("Settings")

x_min = st.sidebar.slider("X-axis minimum", -10.0, 0.0, -5.0, step=0.5)
x_max = st.sidebar.slider("X-axis maximum", 0.0, 10.0, 5.0, step=0.5)

x = np.linspace(x_min, x_max, 1000)
y = np.tanh(x)

fig, ax = plt.subplots(figsize=(12, 7))
ax.plot(x, y, color="#2ca02c", linewidth=4, label="tanh(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)")
ax.axhline(0, color='gray', linewidth=1, linestyle='--', alpha=0.8)
ax.axvline(0, color='gray', linewidth=1, linestyle='--', alpha=0.8)
ax.axhline(1, color='gray', linestyle='--', alpha=0.6)
ax.axhline(-1, color='gray', linestyle='--', alpha=0.6)
ax.grid(True, alpha=0.3)
ax.set_xlabel("Input (x)", fontsize=14)
ax.set_ylabel("Output", fontsize=14)
ax.set_title("Hyperbolic Tangent (Tanh)", fontsize=18)
ax.legend(fontsize=14, loc="upper left")
ax.set_ylim(-1.1, 1.1)

st.pyplot(fig)

st.info("**Formula:** tanh(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ) \n\n" 
" →  Zero-centered, output in (-1, 1)")