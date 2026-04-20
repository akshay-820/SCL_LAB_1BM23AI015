# 4) Intelligent Water Drops (IWD) algorithm

import random

N = 5
MAX_ITER = 10   # keep small for readable output

dist = [
    [0, 2, 9, 10, 7],
    [2, 0, 6, 4, 3],
    [9, 6, 0, 8, 5],
    [10, 4, 8, 0, 6],
    [7, 3, 5, 6, 0]
]

soil = [[1000.0 for _ in range(N)] for _ in range(N)]


def select_next(current, visited):
    probabilities = []
    total = 0

    for j in range(N):
        if not visited[j]:
            prob = 1.0 / (soil[current][j] + 1e-6)
            probabilities.append((j, prob))
            total += prob

    r = random.uniform(0, total)
    cumulative = 0

    for city, prob in probabilities:
        cumulative += prob
        if cumulative >= r:
            return city

    return probabilities[-1][0]


best_path = []
best_cost = float('inf')

for iteration in range(MAX_ITER):
    visited = [False] * N
    path = []

    current = random.randint(0, N - 1)
    path.append(current)
    visited[current] = True

    total_cost = 0

    print(f"\n--- Iteration {iteration + 1} ---")

    for step in range(N - 1):
        next_city = select_next(current, visited)

        print(f"Move: {current} → {next_city}")

        path.append(next_city)
        visited[next_city] = True

        total_cost += dist[current][next_city]

        delta_soil = 1.0 / (dist[current][next_city] + 1e-6)
        soil[current][next_city] -= delta_soil

        current = next_city

    # Return to start
    total_cost += dist[current][path[0]]
    print(f"Return: {current} → {path[0]}")

    print("Path:", path)
    print("Cost:", total_cost)

    # Update best
    if total_cost < best_cost:
        best_cost = total_cost
        best_path = path[:]
        print(" New BEST solution found!")

    print("Best so far:", best_path, "Cost:", best_cost)


print("\n=== FINAL RESULT ===")
print("Best Path:", best_path)
print("Best Cost:", best_cost)
