# 9. Defuzzification

# Example fuzzy output set
# x = values, mu = membership values

x = [0, 1, 2, 3, 4, 5]
mu = [0.0, 0.2, 0.5, 0.8, 0.4, 0.1]

def centroid_defuzzification(x, mu):
    numerator = 0
    denominator = 0

    for i in range(len(x)):
        numerator += x[i] * mu[i]
        denominator += mu[i]

    if denominator == 0:
        return 0

    return numerator / denominator


result = centroid_defuzzification(x, mu)

print("Crisp Output (Centroid):", result)