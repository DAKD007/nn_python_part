import numpy as np
import matplotlib.pyplot as plt

# 1. Generate a range of basic error values
errors = np.linspace(-1.3, 1.3, 1000)

# 2. Calculate the penalty for MSE and MAE
mse = errors ** 2
mae = np.abs(errors)

# 3. Set up the plot
plt.figure(figsize=(8, 6))

# Plot MSE and MAE
plt.plot(errors, mse, label='MSE (Squared Error)', color='blue', linewidth=2)
plt.plot(errors, mae, label='MAE (Absolute Error)', color='red', linewidth=2)

# 4. Format the graph for readability
plt.title('Comparison of MSE vs. MAE', fontsize=14)
plt.xlabel('Error', fontsize=12)
plt.ylabel('Loss', fontsize=12)

# Add grid and axes lines
plt.axhline(0, color='black', linewidth=1)
plt.axvline(0, color='black', linewidth=1)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=12)

# 5. Save as an SVG file
filename = 'mse_vs_mae.svg'
plt.savefig(filename, format='svg', bbox_inches='tight')

print(f"Graph successfully saved as '{filename}' in current directory.")