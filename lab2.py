# 2) Artificial Bee Colony (ABC) Optimization

import numpy as np

def sphere(position: np.ndarray) -> float:
    return np.sum(position ** 2)


def artificial_bee_colony(
    objective,
    lower_bound: float,
    upper_bound: float,
    dimensions: int,
    colony_size: int  = 40,
    iterations: int   = 250,
    scout_limit: int  = 15,
    verbose: bool     = False,
):

    sources  = np.random.uniform(lower_bound, upper_bound, (colony_size, dimensions))
    fitness  = np.array([objective(s) for s in sources])
    trials   = np.zeros(colony_size)

    global_best_idx  = np.argmin(fitness)
    global_best_pos  = sources[global_best_idx].copy()
    global_best_val  = fitness[global_best_idx]

    for iteration in range(iterations):

        # Selection probabilities (roulette based on relative quality)
        quality = fitness.max() - fitness
        probs   = quality / quality.sum() if quality.sum() > 0 else np.ones(colony_size) / colony_size

        # Employed & onlooker phases
        for phase in range(2):          # 0 → employed,  1 → onlooker
            for idx in range(colony_size):
                source_idx = np.random.choice(colony_size, p=probs) if phase else idx

                # Pick a distinct neighbour
                neighbour_idx  = np.random.randint(colony_size - 1)
                neighbour_idx += (neighbour_idx >= source_idx)

                # Generate candidate solution via perturbation
                phi       = np.random.uniform(-1, 1, dimensions)
                candidate = sources[source_idx] + phi * (sources[source_idx] - sources[neighbour_idx])
                candidate = np.clip(candidate, lower_bound, upper_bound)
                candidate_fitness = objective(candidate)

                # Greedy selection
                if candidate_fitness < fitness[source_idx]:
                    sources[source_idx] = candidate
                    fitness[source_idx] = candidate_fitness
                    trials[source_idx]  = 0
                else:
                    trials[source_idx] += 1

        # Scout phase — abandon exhausted sources
        exhausted = trials > scout_limit
        if exhausted.any():
            num_scouts            = exhausted.sum()
            sources[exhausted]    = np.random.uniform(lower_bound, upper_bound, (num_scouts, dimensions))
            fitness[exhausted]    = [objective(s) for s in sources[exhausted]]
            trials[exhausted]     = 0

        # Track global best
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < global_best_val:
            global_best_pos = sources[current_best_idx].copy()
            global_best_val = fitness[current_best_idx]

        if verbose and (iteration + 1) % 25 == 0:
            print(f"  [{iteration + 1:>4} / {iterations}]  best = {global_best_val:.6f}")

    return global_best_pos, global_best_val

best_position, best_value = artificial_bee_colony(
    sphere,
    lower_bound = -6,
    upper_bound =  6,
    dimensions  =  2,
    verbose     = True,
)

print("\nBest position :", best_position)
print("Minimum value :", best_value)