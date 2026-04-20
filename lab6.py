# 6) Fuzzy Logic Optimizer

import numpy as np

def sphere(position: np.ndarray) -> float:
    return np.sum(position ** 2)

def triangular_membership(x: float) -> tuple[float, float, float]:
    low  = max(0.0, (0.5 - x) / 0.5)
    mid  = 1.0 - abs(x - 0.5) / 0.5
    high = max(0.0, (x - 0.5) / 0.5)
    return low, mid, high

def fuzzy_optimizer(
    objective,
    lower_bound:  float,
    upper_bound:  float,
    dimensions:   int,
    population:   int = 40,
    iterations:   int = 150,
):

    positions    = np.random.uniform(lower_bound, upper_bound, (population, dimensions))
    fitness      = np.array([objective(p) for p in positions])

    best_pos     = positions[np.argmin(fitness)].copy()
    best_val     = fitness.min()
    history      = []

    for _ in range(iterations):

        for idx in range(population):

            # Normalise this agent's fitness to [0, 1]
            normalised = fitness[idx] / (fitness.max() + 1e-9)
            low, mid, high = triangular_membership(normalised)

            # Fuzzy rule → step magnitude
            if low > mid and low > high:
                step = np.random.uniform(-0.12, 0.12, dimensions)   # bold exploration
            elif mid >= low and mid >= high:
                step = np.random.uniform(-0.06, 0.06, dimensions)   # moderate search
            else:
                step = np.random.uniform(-0.02, 0.02, dimensions)   # fine refinement

            # Apply step and evaluate
            positions[idx] = np.clip(positions[idx] + step, lower_bound, upper_bound)
            new_fitness     = objective(positions[idx])
            fitness[idx]    = new_fitness

            # Update global best
            if new_fitness < best_val:
                best_pos = positions[idx].copy()
                best_val = new_fitness

        history.append(best_val)

    return best_pos, best_val, np.array(history)

best_position, best_value, convergence = fuzzy_optimizer(
    sphere,
    lower_bound = -6.0,
    upper_bound =  6.0,
    dimensions  =  2,
)

print("Best position  :", best_position)
print("Best value     :", best_value)
print("Convergence    :", convergence)