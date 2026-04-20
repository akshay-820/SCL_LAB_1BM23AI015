# 1) Ant Colony Optimization

import numpy as np

class AntColony:
    def __init__(self, distances, num_ants=15, elite_ants=4, iterations=150, evaporation=0.85, alpha=1, beta=3):
        self.distances    = distances
        self.num_cities   = len(distances)
        self.pheromones   = np.ones((self.num_cities, self.num_cities)) / self.num_cities
        self.num_ants     = num_ants
        self.elite_ants   = elite_ants
        self.iterations   = iterations
        self.evaporation  = evaporation
        self.alpha        = alpha   # pheromone influence
        self.beta         = beta    # distance influence

    def run(self):
        best_route, best_cost = None, np.inf

        for _ in range(self.iterations):
            all_routes = [self._build_route(start=0) for _ in range(self.num_ants)]

            # Evaporate pheromones globally
            self.pheromones *= self.evaporation

            # Reinforce trails from the top-performing ants
            top_routes = sorted(all_routes, key=lambda x: x[1])[:self.elite_ants]
            for route, cost in top_routes:
                for city_a, city_b in zip(route, route[1:]):
                    self.pheromones[city_a, city_b] += 1.0 / cost

            # Track the global best
            candidate_route, candidate_cost = min(all_routes, key=lambda x: x[1])
            if candidate_cost < best_cost:
                best_route, best_cost = candidate_route, candidate_cost

        return best_route, best_cost

    def _build_route(self, start):
        visited   = {start}
        route     = [start]
        total_cost = 0
        current   = start

        while len(visited) < self.num_cities:
            attractiveness = (
                self.pheromones[current] ** self.alpha
                * (1.0 / self.distances[current]) ** self.beta
            )
            attractiveness[list(visited)] = 0
            probabilities = attractiveness / attractiveness.sum()

            next_city = np.random.choice(self.num_cities, p=probabilities)
            total_cost += self.distances[current, next_city]
            current = next_city
            visited.add(current)
            route.append(current)

        # Return to start
        total_cost += self.distances[current, start]
        return route + [start], total_cost

distances = np.array([
    [np.inf,  3,      4,      6,      8    ],
    [3,       np.inf, 5,      9,      2    ],
    [4,       5,      np.inf, 1,      4    ],
    [6,       9,      1,      np.inf, 3    ],
    [8,       2,      4,      3,      np.inf],
])

colony = AntColony(distances, num_ants=20, elite_ants=5, iterations=200)
best_route, best_cost = colony.run()

print("Best route found :", best_route)
print("Total travel cost:", best_cost)