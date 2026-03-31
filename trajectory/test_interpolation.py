import math
import matplotlib.pyplot as plt

def ease_in_out_power(t, power=2.0):
    """
    Configurable power easing function: slow start, fast middle, slow end
    
    Args:
        t: Parameter from 0 to 1 (normalized position in segment)
        power: Controls smoothness
            1.0 = almost linear (slight easing)
            2.0 = quadratic (moderate easing)
            3.0 = cubic (strong easing)
            4.0+ = very smooth (extreme easing)
    
    Returns:
        Eased value from 0 to 1
    """
    if t < 0.5:
        return (2 * t) ** power / 2
    else:
        return 1 - ((-2 * t + 2) ** power) / 2

def sigmoid_interpolate(start, end, t, power=2.0):
    """
    Smooth interpolation: slow start, fast middle, slow end
    Uses configurable power easing for S-curve that reaches 0 at t=0 and 1 at t=1
    
    Args:
        start: Starting value
        end: Ending value
        t: Parameter from 0 to 1 (normalized position in segment)
        power: Controls easing smoothness (1=linear, 2=quad, 3=cubic, 4+=very smooth)
    
    Returns:
        Interpolated value
    """
    # Use ease_in_out_power for configurable S-curve
    eased_t = ease_in_out_power(t, power)
    return start + (end - start) * eased_t

def linear_interpolate(start, end, t):
    """
    Linear interpolation: constant rate of change
    
    Args:
        start: Starting value
        end: Ending value
        t: Parameter from 0 to 1 (normalized position in segment)
    
    Returns:
        Interpolated value
    """
    return start + (end - start) * t

# Test both interpolation methods
start_z = 10.0
end_z = 13.0
num_points = 5

ts = [i / (num_points - 1) for i in range(num_points)]
linear_vals = [linear_interpolate(start_z, end_z, t) for t in ts]

# Test different easing powers
easing_powers = [1.0, 1.5, 2.0, 3.0, 4.0]
eased_vals_dict = {}
for power in easing_powers:
    eased_vals_dict[power] = [sigmoid_interpolate(start_z, end_z, t, power) for t in ts]

# Calculate step differences for linear and all easing powers
linear_steps = [linear_vals[i+1] - linear_vals[i] for i in range(len(linear_vals)-1)]
eased_steps_dict = {}
for power in easing_powers:
    eased_vals = eased_vals_dict[power]
    eased_steps_dict[power] = [eased_vals[i+1] - eased_vals[i] for i in range(len(eased_vals)-1)]

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Interpolation curves - all easing powers
ax = axes[0, 0]
ax.plot(range(num_points), linear_vals, 'k--', label='Linear (reference)', linewidth=2, markersize=3)
colors = ['blue', 'cyan', 'red', 'orange', 'purple']
for power, color in zip(easing_powers, colors):
    ax.plot(range(num_points), eased_vals_dict[power], '.-', label=f'Power={power}', 
            linewidth=2, markersize=3, color=color)
ax.set_xlabel('Step')
ax.set_ylabel('Altitude (m)')
ax.set_title('Interpolation with Different Easing Powers')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Step differences (velocity) for all easing powers
ax = axes[0, 1]
ax.plot(range(len(linear_steps)), linear_steps, 'k--', label='Linear', linewidth=2, markersize=3)
for power, color in zip(easing_powers, colors):
    ax.plot(range(len(eased_steps_dict[power])), eased_steps_dict[power], '.-', 
            label=f'Power={power}', linewidth=2, markersize=3, color=color)
ax.set_xlabel('Step')
ax.set_ylabel('Height change per step (m)')
ax.set_title('Velocity Profile: Different Easing Powers')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Raw easing curves (0 to 1)
ax = axes[1, 0]
ax.plot(ts, ts, 'k--', linewidth=2, label='Linear (reference)')
for power, color in zip(easing_powers, colors):
    eased_norm = [ease_in_out_power(t, power) for t in ts]
    ax.plot(ts, eased_norm, '-', linewidth=2, label=f'Power={power}', color=color)
ax.set_xlabel('Normalized position (0 to 1)')
ax.set_ylabel('Normalized value (0 to 1)')
ax.set_title('Raw Easing Curves')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 4: Acceleration (second derivative) for selected powers
ax = axes[1, 1]
linear_accel = [linear_steps[i+1] - linear_steps[i] if i+1 < len(linear_steps) else 0 for i in range(len(linear_steps))]
ax.plot(range(len(linear_accel)), linear_accel, 'k--', label='Linear', linewidth=2)
for power, color in zip([1.0, 2.0, 3.0, 4.0], colors[:-1]):
    eased_accel = [eased_steps_dict[power][i+1] - eased_steps_dict[power][i] if i+1 < len(eased_steps_dict[power]) else 0 for i in range(len(eased_steps_dict[power]))]
    ax.plot(range(len(eased_accel)), eased_accel, '.-', label=f'Power={power}', linewidth=2, color=color)
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax.set_xlabel('Step')
ax.set_ylabel('Acceleration')
ax.set_title('Acceleration Profile')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Print some statistics
print("=" * 80)
print("EASING POWER COMPARISON")
print("=" * 80)
print(f"\nStart value: {start_z}, End value: {end_z}, Total change: {end_z - start_z}")
print(f"Number of steps: {num_points}\n")

for power in easing_powers:
    eased_vals = eased_vals_dict[power]
    eased_steps = eased_steps_dict[power]
    print(f"\nPower = {power}:")
    print(f"  First step: {eased_vals[0]:.4f} → {eased_vals[1]:.4f} (diff: {eased_steps[0]:.6f})")
    print(f"  Last step:  {eased_vals[-2]:.4f} → {eased_vals[-1]:.4f} (diff: {eased_steps[-1]:.6f})")
    print(f"  Step range: {min(eased_steps):.6f} to {max(eased_steps):.6f}")
    print(f"  Smoothness ratio: {max(eased_steps) / min(eased_steps) if min(eased_steps) > 0 else float('inf'):.2f}x")
