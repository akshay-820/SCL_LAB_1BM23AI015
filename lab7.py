# 7. Genetic Algorithm
import numpy as np

# GA  = Genetic Algorithm
# obj = objective function
# lb  = lower bound
# ub  = upper bound
# dim = dimension
# npop = population size
# mi  = max iterations
# pc  = crossover probability
# pm  = mutation probability

def ga(obj, lb, ub, dim, npop=30, mi=100, pc=0.8, pm=0.1):

    pop = np.random.uniform(lb, ub, (npop, dim))
    fit = np.array([obj(x) for x in pop])

    best = pop[np.argmin(fit)].copy()
    best_val = fit.min()
    hist = []

    for _ in range(mi):

        new_pop = []

        while len(new_pop) < npop:

            # selection (tournament)
            i, j = np.random.randint(0, npop, 2)
            p1 = pop[i] if fit[i] < fit[j] else pop[j]

            i, j = np.random.randint(0, npop, 2)
            p2 = pop[i] if fit[i] < fit[j] else pop[j]

            c1, c2 = p1.copy(), p2.copy()

            # crossover
            if np.random.rand() < pc:
                point = np.random.randint(1, dim)
                c1[:point], c2[:point] = p2[:point], p1[:point]

            # mutation
            for c in [c1, c2]:
                if np.random.rand() < pm:
                    m = np.random.randint(dim)
                    c[m] = np.random.uniform(lb, ub)

            new_pop.extend([c1, c2])

        pop = np.array(new_pop[:npop])
        pop = np.clip(pop, lb, ub)

        fit = np.array([obj(x) for x in pop])

        idx = np.argmin(fit)
        if fit[idx] < best_val:
            best = pop[idx].copy()
            best_val = fit[idx]

        hist.append(best_val)

    return best, best_val, np.array(hist)


def sphere(x):
    return np.sum(x**2)


best, val, history = ga(sphere, -5.12, 5.12, dim=2)

print("Best Position:", best)
print("Best Value:", val)
print("Best Value per Iteration:", history)