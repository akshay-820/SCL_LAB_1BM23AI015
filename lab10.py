import numpy as np

# Membership functions
def low(x):
    return max(0, min(1, (50 - x) / 50))

def medium(x):
    return max(0, min((x - 25) / 25, (75 - x) / 25))

def high(x):
    return max(0, min(1, (x - 50) / 50))

# Input
x = float(input("Enter value: "))

# Fuzzification
l = low(x)
m = medium(x)
h = high(x)

# Rule base (example)
rule1 = l   # low → low
rule2 = m   # medium → medium
rule3 = h   # high → high

# Defuzzification (Centroid)
numerator = rule1*25 + rule2*50 + rule3*75
denominator = rule1 + rule2 + rule3

output = numerator / denominator if denominator != 0 else 0

print("Defuzzified Output:", output)