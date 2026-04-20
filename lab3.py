# 3) Firefly algorithm

import numpy as np

# FA   = Firefly Algorithm
# obj  = objective function
# lb   = lower bound
# ub   = upper bound
# dim  = dimension
# nf   = number of fireflies
# mi   = max iterations
# a    = alpha (randomness parameter)
# b0   = beta0 (initial attractiveness)
# g    = gamma (light absorption coefficient)
# ff   = fireflies
# fit  = intensity / fitness values
# r    = distance
# b    = attractiveness
# hist = best fitness history

def fa(obj, lb, ub, dim, nf=30, mi=100, a=0.5, b0=1.0, g=1.0):

    ff = np.random.uniform(lb, ub, (nf, dim))
    fit = np.array([obj(x) for x in ff])
    hist = []

    best = ff[np.argmin(fit)].copy()
    best_val = fit.min()

    for _ in range(mi):
        for i in range(nf):
            for j in range(nf):
                if fit[j] < fit[i]:
                    r = np.linalg.norm(ff[i] - ff[j])
                    b = b0 * np.exp(-g * r**2)
                    ff[i] = ff[i] + b * (ff[j] - ff[i]) + \
                            a * (np.random.rand(dim) - 0.5) * (ub - lb)
                    ff[i] = np.clip(ff[i], lb, ub)
                    fit[i] = obj(ff[i])

        idx = np.argmin(fit)
        if fit[idx] < best_val:
            best, best_val = ff[idx].copy(), fit[idx]

        hist.append(best_val)

    worst_val = fit.max()
    return best, best_val, worst_val, np.array(hist)


def sphere(x):
    return np.sum(x**2)


best, val, worst, history = fa(sphere, -5.12, 5.12, dim=2)

print("Best Solution:", best)
print("Best Value:", val)
print("Worst Final Value:", worst)
print("Best Value per Iteration:", history)