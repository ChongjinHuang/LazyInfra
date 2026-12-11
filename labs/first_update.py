from math import exp, log1p


def forward(weight):
    probability = 1 / (1 + exp(-weight))
    loss = log1p(exp(-weight))
    return probability, loss


w = 0.0
probability, loss = forward(w)
print(f"前向      w={w:.4f}, P(很)={probability:.4f}, loss={loss:.4f}")

gradient = probability - 1
print(f"求导后    w={w:.4f}, grad={gradient:.4f}")

w -= 0.2 * gradient
new_probability, new_loss = forward(w)
print(f"更新后    w={w:.4f}, P(很)={new_probability:.4f}, loss={new_loss:.4f}")
