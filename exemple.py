
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
from rigid_transformation_2D import rigid_transformation  

# reference data sin(x)
x_ref = np.linspace(0, 4*np.pi, 100)
y_ref = np.sin(x_ref)

# generation on measured data
theta = np.radians(20)  # rotation of 20 degres
R_true = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta),  np.cos(theta)]])
t_true = np.array([1.5, -0.5])  # translation

ref_points = np.vstack((x_ref, y_ref)).T
meas_points_clean  = (R_true @ ref_points.T).T + t_true

# simulate measurement noise
noise_level = 0.1  # Adjust noise amplitude
noise = np.random.normal(scale=noise_level, size=meas_points_clean.shape)
meas_points_noisy = meas_points_clean + noise

# simulate a spline
x_meas_noisy, y_meas_noisy = meas_points_noisy[:, 0], meas_points_noisy[:, 1]
x_meas_clean, y_meas_clean = meas_points_clean[:, 0], meas_points_clean[:, 1]

x_fine_ref, y_fine_ref = x_ref, y_ref

# Sort noisy data to compute spline
sort_idx = np.argsort(x_meas_noisy)
x_meas_noisy_sorted = x_meas_noisy[sort_idx]
y_meas_noisy_sorted = y_meas_noisy[sort_idx]

# Spline
spline = UnivariateSpline(x_meas_noisy_sorted, y_meas_noisy_sorted, s=0.5)
x_fine_meas = np.linspace(x_meas_noisy_sorted.min(), x_meas_noisy_sorted.max(), 500)
y_fine_meas = spline(x_fine_meas)

# Use the rigid transformation fonction
x_aligned, y_aligned, x_fine_aligned, y_fine_aligned = rigid_transformation(x_ref, y_ref, x_meas_noisy, y_meas_noisy, x_fine_ref, y_fine_ref,x_fine_meas, y_fine_meas)


# Plot before and after alignement
plt.figure(figsize=(10,6))
plt.plot(x_ref, y_ref, 'b-', linewidth=3, label='Reference data')
plt.scatter(x_ref, y_ref, c='blue', s=30)

plt.scatter(x_meas_noisy, y_meas_noisy, c='red', marker='x', label='Measured raw data (before alignment)')
plt.plot(x_fine_meas, y_fine_meas, 'orange', linewidth=2, label='Measured spline data (before alignment)')

plt.plot(x_aligned, y_aligned, 'g-', linewidth=2, label='Measured raw data (after alignment)')
plt.plot(x_fine_aligned, y_fine_aligned, 'purple', linewidth=2, label='Measured spline data (after alignment)')

plt.legend()
plt.title('Rigid alignment of 2D data')
plt.xlabel('X')
plt.ylabel('Y')
plt.axis('equal')
plt.grid(True)
plt.show()
