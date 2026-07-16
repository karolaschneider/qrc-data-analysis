import matplotlib.pyplot as plt
import numpy as np

# Sample data
t = np.linspace(0, 10, 200)
clean_signal = np.sin(t)
std_signal = np.std(clean_signal)

plt.plot(t, clean_signal, color='black', label='Clean Signal', linewidth=2)

# Visualize 2-3 levels
for level, color in zip([0.1, 0.5, 1.0], ['blue', 'orange', 'red']):
    upper = clean_signal + (level * std_signal)
    lower = clean_signal - (level * std_signal)
    plt.fill_between(t, lower, upper, color=color, alpha=0.2, label=f'Noise Level {level}')

plt.legend()
plt.title("Visualization of Gaussian Noise Envelopes")
plt.show()