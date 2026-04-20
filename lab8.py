# 8) Particle Swarm Optimization

import random

NUM_CITIES    = 6
NUM_PARTICLES = 15
MAX_ITER      = 25

distance_matrix = [
    [0,  3,  8, 11,  6,  4],
    [3,  0,  5,  7,  2,  9],
    [8,  5,  0,  6,  4,  3],
    [11, 7,  6,  0,  5,  8],
    [6,  2,  4,  5,  0,  7],
    [4,  9,  3,  8,  7,  0],
]

def route_cost(route: list[int]) -> int:
    """Sum of edge weights along a closed tour."""
    leg_costs  = sum(distance_matrix[route[i]][route[i + 1]] for i in range(len(route) - 1))
    return_leg = distance_matrix[route[-1]][route[0]]
    return leg_costs + return_leg


def swap_cities(route: list[int], idx_a: int, idx_b: int) -> list[int]:
    """Return a new route with two cities swapped — does not mutate the original."""
    updated          = route[:]
    updated[idx_a], updated[idx_b] = updated[idx_b], updated[idx_a]
    return updated

def make_particle(num_cities: int) -> dict:
    """Create a single randomly initialised particle."""
    route = list(range(num_cities))
    random.shuffle(route)
    return {
        "position":      route,
        "best_position": route[:],
        "best_cost":     route_cost(route),
    }

swarm = [make_particle(NUM_CITIES) for _ in range(NUM_PARTICLES)]

global_best        = min(swarm, key=lambda p: p["best_cost"])
global_best_route  = global_best["best_position"][:]
global_best_cost   = global_best["best_cost"]

print(f"{'Iteration':>10}  |  Best Cost")
print("-" * 25)

for iteration in range(1, MAX_ITER + 1):

    for particle in swarm:
        candidate = particle["position"][:]

        # Velocity step — apply two random swaps to explore neighbourhood
        for _ in range(2):
            city_a, city_b = random.sample(range(NUM_CITIES), 2)
            candidate      = swap_cities(candidate, city_a, city_b)

        cost = route_cost(candidate)

        # Update particle's personal best
        if cost < particle["best_cost"]:
            particle["best_cost"]     = cost
            particle["best_position"] = candidate[:]

        # Update global best
        if cost < global_best_cost:
            global_best_cost  = cost
            global_best_route = candidate[:]

        particle["position"] = candidate[:]

    print(f"{iteration:>10}  |  {global_best_cost}")

print("\nOptimal route :", global_best_route)
print("Minimum cost  :", global_best_cost)