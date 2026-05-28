import random

# =========================
# Utilidades de bits
# =========================

def bits_to_int(bits):
    x = 0
    for i, b in enumerate(bits):
        if b:
            x |= (1 << i)
    return x

def int_to_bits(x, n_bits):
    return [1 if (x >> i) & 1 else 0 for i in range(n_bits)]

# =========================
# Neurona binaria con pesos en bigint
# =========================

class BinaryNeuron:
    def __init__(self, n_inputs, bias=None):
        self.n_inputs = n_inputs

        w = 0
        for i in range(n_inputs):
            if random.random() < 0.5:
                w |= (1 << i)
        self.w = w

        self.bias = bias if bias is not None else n_inputs // 2

    def forward_int(self, x_int):
        xnor = ~(self.w ^ x_int)
        mask = (1 << self.n_inputs) - 1
        xnor &= mask
        count = xnor.bit_count()
        return 1 if count >= self.bias else 0

    def forward_bits(self, x_bits):
        x_int = bits_to_int(x_bits)
        return self.forward_int(x_int)

    def clone(self):
        n = BinaryNeuron(self.n_inputs, self.bias)
        n.w = self.w
        return n

    def mutate(self, p_flip=0.1, p_bias=0.3):
        # mutar bits de pesos
        for i in range(self.n_inputs):
            if random.random() < p_flip:
                self.w ^= (1 << i)
        # mutar bias
        if random.random() < p_bias:
            self.bias += random.choice([-1, 1])
            if self.bias < 0:
                self.bias = 0
            if self.bias > self.n_inputs:
                self.bias = self.n_inputs

# =========================
# Capa binaria
# =========================

class BinaryLayer:
    def __init__(self, n_in, n_out):
        self.n_in = n_in
        self.n_out = n_out
        self.neurons = [BinaryNeuron(n_in) for _ in range(n_out)]

    def forward_int(self, x_int):
        return [n.forward_int(x_int) for n in self.neurons]

    def forward_bits(self, x_bits):
        x_int = bits_to_int(x_bits)
        return self.forward_int(x_int)

    def clone(self):
        layer = BinaryLayer(self.n_in, self.n_out)
        layer.neurons = [n.clone() for n in self.neurons]
        return layer

    def mutate(self, p_flip=0.1, p_bias=0.3):
        for n in self.neurons:
            n.mutate(p_flip, p_bias)

# =========================
# Red binaria multicapa
# =========================

class BinaryNet:
    def __init__(self, sizes):
        self.sizes = sizes
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(BinaryLayer(sizes[i], sizes[i+1]))

    def forward_bits(self, x_bits):
        x_int = bits_to_int(x_bits)
        for layer in self.layers:
            out_bits = layer.forward_int(x_int)
            x_int = bits_to_int(out_bits)
        return out_bits

    def clone(self):
        net = BinaryNet(self.sizes)
        net.layers = [layer.clone() for layer in self.layers]
        return net

    def mutate(self, p_flip=0.1, p_bias=0.3):
        for layer in self.layers:
            layer.mutate(p_flip, p_bias)

# =========================
# Funciones de entrenamiento (búsqueda local)
# =========================

def loss_net(net, dataset):
    """
    dataset: lista de (x_bits, y_bits)
    pérdida = número total de errores (Hamming)
    """
    total = 0
    for x_bits, y_bits in dataset:
        y_pred = net.forward_bits(x_bits)
        # rellenar si tamaños distintos
        m = max(len(y_bits), len(y_pred))
        y_true = list(y_bits) + [0]*(m - len(y_bits))
        y_pred = list(y_pred) + [0]*(m - len(y_pred))
        total += sum(abs(a - b) for a, b in zip(y_true, y_pred))
    return total

def train_hill_climb(net, dataset, iters=5000, p_flip=0.1, p_bias=0.3, verbose=True):
    best = net.clone()
    best_loss = loss_net(best, dataset)

    if verbose:
        print(f"Loss inicial: {best_loss}")

    for it in range(1, iters+1):
        candidate = best.clone()
        candidate.mutate(p_flip=p_flip, p_bias=p_bias)
        cand_loss = loss_net(candidate, dataset)

        if cand_loss <= best_loss:
            best = candidate
            best_loss = cand_loss

        if verbose and it % (iters//10 or 1) == 0:
            print(f"Iter {it}/{iters} - mejor loss: {best_loss}")
        if best_loss == 0:
            if verbose:
                print(f"Convergió en {it} iteraciones con loss 0.")
            break

    return best, best_loss

# =========================
# Ejemplo: aprender XOR (2 bits -> 1 bit)
# =========================

if __name__ == "__main__":
    # Red: 2 entradas, 4 ocultas, 1 salida
    net = BinaryNet([2, 4, 1])

    # XOR
    dataset = [
        ([0, 0], [1]),
        ([0, 1], [0]),
        ([1, 0], [0]),
        ([1, 1], [1]),
    ]

    print("Entrenando para XOR binario...")
    best_net, best_loss = train_hill_climb(net, dataset, iters=10000, p_flip=0.1, p_bias=0.2)

    print("\nResultados finales:")
    for x_bits, y_bits in dataset:
        y_pred = best_net.forward_bits(x_bits)
        print(f"{x_bits} -> pred: {y_pred}  /  real: {y_bits}")
    print("Loss final:", best_loss)
