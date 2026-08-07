import math, random

class NeuralNet:
    def __init__(self, input_size, hidden_size=8, lr=0.01, epochs=300):
        self.lr = lr
        self.epochs = epochs
        self.w1 = [[random.gauss(0, math.sqrt(2/input_size)) for _ in range(hidden_size)] for _ in range(input_size)]
        self.b1 = [0.0]*hidden_size
        self.w2 = [random.gauss(0, math.sqrt(2/hidden_size)) for _ in range(hidden_size)]
        self.b2 = 0.0

    def _sigmoid(self, x):
        if x > 500: return 1.0
        if x < -500: return 0.0
        return 1/(1+math.exp(-x))

    def forward(self, x):
        h = [self._sigmoid(sum(x[i]*self.w1[i][j] for i in range(len(x))) + self.b1[j]) for j in range(len(self.b1))]
        out = self._sigmoid(sum(h[j]*self.w2[j] for j in range(len(h))) + self.b2)
        return h, out

    def fit(self, X, y):
        n_features = len(X[0])
        for epoch in range(self.epochs):
            total_loss = 0
            for i in range(len(X)):
                h, out = self.forward(X[i])
                error = out - y[i]
                dout = error * out * (1-out)
                dw2 = [h[j]*dout for j in range(len(h))]
                db2 = dout
                dh = [dout * self.w2[j] * h[j]*(1-h[j]) for j in range(len(h))]
                dw1 = [[X[i][k]*dh[j] for j in range(len(h))] for k in range(n_features)]
                db1 = dh
                for j in range(len(h)):
                    self.w2[j] -= self.lr * dw2[j]
                    for k in range(n_features):
                        self.w1[k][j] -= self.lr * dw1[k][j]
                    self.b1[j] -= self.lr * db1[j]
                self.b2 -= self.lr * db2
                total_loss += -y[i]*math.log(max(out,1e-15)) - (1-y[i])*math.log(max(1-out,1e-15))
