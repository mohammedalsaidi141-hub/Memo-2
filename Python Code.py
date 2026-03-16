
import numpy as np
import scipy.integrate as spi
import matplotlib.pyplot as plt
import pandas as pd



def reactor_volume(T_C, P=40, x_final=0.65, rho_b=1500, F_A0=1515.22):
    # Convert temperature to Kelvin
    T_K = T_C + 273.15

    # Mole fractions
    y_CO = 0.15
    y_H2 = 0.55
    y_CO2 = 0.05
    y_H2O = 0.20
    y_N2 = 0.02
    y_CH4 = 0.03

    y_total = y_CO + y_H2 + y_CO2 + y_H2O + y_N2 + y_CH4

    # Initial partial pressures
    p_A0 = P * (y_CO / y_total)
    p_B0 = P * (y_H2O / y_total)

    # Equilibrium and rate constants
    k_eq = np.exp((4577.8 / T_K) - 4.33)
    k = 1.85e-5 * np.exp(-1855.5 / (8.314 * T_K))

    # Convert flowrate from kmol/h to mol/min
    F_A0 = F_A0 * 1000 / 60

    def rate_function(X):
        X = min(max(X, 0.0), 0.999999)

        p_A = p_A0 * (1 - X)
        p_B = p_B0 * (1 - X)
        p_C = p_A0 * (y_CO2 / y_CO) * X
        p_D = p_A0 * (y_H2 / y_CO) * X

        r_A = max(k * (p_A * p_B - (p_C * p_D / k_eq)), 1e-10)

        return F_A0 / r_A

    W_g, _ = spi.quad(rate_function, 0, x_final)
    V_reactor = W_g / rho_b / 1000  # m^3

    return W_g, V_reactor



def conversion_from_weight(T_C, W_kg, P=40, F_A0=1515.22):
    # Convert temperature to Kelvin
    T_K = T_C + 273.15

    # Mole fractions
    y_CO = 0.15
    y_H2 = 0.55
    y_CO2 = 0.05
    y_H2O = 0.20
    y_N2 = 0.02
    y_CH4 = 0.03

    y_total = y_CO + y_H2 + y_CO2 + y_H2O + y_N2 + y_CH4

    # Initial partial pressures
    p_A0 = P * (y_CO / y_total)
    p_B0 = P * (y_H2O / y_total)

    # Equilibrium and rate constants
    k_eq = np.exp((4577.8 / T_K) - 4.33)
    k = 1.85e-5 * np.exp(-1855.5 / (8.314 * T_K))

    # Convert flowrate from kmol/h to mol/min
    F_A0 = F_A0 * 1000 / 60

    # Convert catalyst weight from kg to g
    W_target_g = W_kg * 1000

    def dX_dW(W, X):
        X_val = min(max(X[0], 0.0), 0.999999)

        p_A = p_A0 * (1 - X_val)
        p_B = p_B0 * (1 - X_val)
        p_C = p_A0 * (y_CO2 / y_CO) * X_val
        p_D = p_A0 * (y_H2 / y_CO) * X_val

        r_A = max(k * (p_A * p_B - (p_C * p_D / k_eq)), 1e-10)

        return [r_A / F_A0]

    if W_target_g == 0:
        return 0.0

    sol = spi.solve_ivp(
        dX_dW,
        [0, W_target_g],
        [0.0],
        method="RK45",
        max_step=max(W_target_g / 200, 1.0)
    )

    X_final = sol.y[0, -1]
    X_final = min(max(X_final, 0.0), 1.0)

    return X_final



T_user = float(input("Enter Temperature in °C: "))

W_g, V = reactor_volume(T_user, x_final=0.65)
W_kg = W_g / 1000

print("\nResults at your selected temperature:")
print(f"Temperature = {T_user:.2f} °C")
print(f"Catalyst Weight (W) = {W_kg:.2f} kg")
print(f"Reactor Volume (V) = {V:.4f} m^3")



single_df = pd.DataFrame({
    "Temperature (°C)": [T_user],
    "Catalyst Weight (kg)": [W_kg],
    "Reactor Volume (m^3)": [V]
})
single_df.to_csv("reactor_single_result.csv", index=False)



T_range = np.linspace(300, 400, 20)
W_range = np.linspace(0, 2500, 20)

T_grid, W_grid = np.meshgrid(T_range, W_range)
X_grid = np.zeros_like(T_grid, dtype=float)

surface_rows = []

for i in range(W_grid.shape[0]):
    for j in range(T_grid.shape[1]):
        T_val = T_grid[i, j]
        W_val = W_grid[i, j]

        try:
            X_val = conversion_from_weight(T_val, W_val)
        except Exception:
            X_val = np.nan

        X_grid[i, j] = X_val
        surface_rows.append([T_val, W_val, X_val])

surface_df = pd.DataFrame(surface_rows, columns=[
    "Temperature (°C)",
    "Catalyst Weight (kg)",
    "Conversion"
])
surface_df.to_csv("surface_data.csv", index=False)



fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(
    T_grid,
    W_grid,
    X_grid,
    cmap="viridis",
    edgecolor="none"
)

ax.set_xlabel("Temperature (°C)")
ax.set_ylabel("Catalyst Weight (kg)")
ax.set_zlabel("Conversion")
ax.set_title("3D Sensitivity Analysis of Conversion\nwith Temperature and Catalyst Weight")

fig.colorbar(surf, shrink=0.6, aspect=12, label="Conversion")

plt.tight_layout()
plt.savefig("3D_surface_conversion.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nFiles saved successfully:")
print("1. reactor_single_result.csv")
print("2. surface_data.csv")
print("3. 3D_surface_conversion.png")