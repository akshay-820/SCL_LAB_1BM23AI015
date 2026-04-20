# 5) Grey Wolf Optimizer

import numpy as np

# GWO = Grey Wolf Optimizer
# obj = objective function
# lb  = lower bound
# ub  = upper bound
# dim = dimension
# nw  = number of wolves
# mi  = max iterations
# pos = wolf positions
# fit = fitness values
# hist = best fitness history

def gwo(obj, lb, ub, dim, nw=30, mi=100):

    pos = np.random.uniform(lb, ub, (nw, dim))
    fit = np.array([obj(x) for x in pos])

    alpha = np.zeros(dim)
    beta = np.zeros(dim)
    delta = np.zeros(dim)

    alpha_val = np.inf
    beta_val = np.inf
    delta_val = np.inf

    hist = []

    for t in range(mi):

        for i in range(nw):

            f = obj(pos[i])
            fit[i] = f

            if f < alpha_val:
                delta_val, delta = beta_val, beta.copy()
                beta_val, beta = alpha_val, alpha.copy()
                alpha_val, alpha = f, pos[i].copy()

            elif f < beta_val:
                delta_val, delta = beta_val, beta.copy()
                beta_val, beta = f, pos[i].copy()

            elif f < delta_val:
                delta_val, delta = f, pos[i].copy()

        a = 2 - 2 * (t / mi)

        for i in range(nw):
            for d in range(dim):

                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha[d] - pos[i][d])
                X1 = alpha[d] - A1 * D_alpha

                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta[d] - pos[i][d])
                X2 = beta[d] - A2 * D_beta

                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta[d] - pos[i][d])
                X3 = delta[d] - A3 * D_delta

                pos[i][d] = (X1 + X2 + X3) / 3

            pos[i] = np.clip(pos[i], lb, ub)

        hist.append(alpha_val)

    return alpha, alpha_val, np.array(hist)


def sphere(x):
    return np.sum(x**2)


best, val, history = gwo(sphere, -5.12, 5.12, dim=2)

print("Best Position:", best)
print("Best Value:", val)
print("Best Value per Iteration:", history)

