import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -250, 250)))

class CustomLogisticRegression:
    def __init__(self, n_features, learning_rate=0.1, epochs=50):
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.lr = learning_rate
        self.epochs = epochs

    def get_params(self):
        return self.weights.copy(), float(self.bias)

    def set_params(self, weights, bias):
        self.weights = np.array(weights).copy()
        self.bias = float(bias)

    def fit(self, X, y):
        n_samples = X.shape[0]
        for _ in range(self.epochs):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = sigmoid(linear_model)
            
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict_proba(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        return sigmoid(linear_model)
        
    def predict(self, X):
        y_predicted = self.predict_proba(X)
        return [1 if i > 0.5 else 0 for i in y_predicted]

class Client:
    def __init__(self, client_id, X, y):
        self.client_id = client_id
        self.X = X
        self.y = y

    def train(self, global_weights, global_bias, noise_scale=0.01):
        # 1. Initialize local model with global parameters
        model = CustomLogisticRegression(n_features=self.X.shape[1])
        model.set_params(global_weights, global_bias)
        
        # 2. Train on local data
        model.fit(self.X, self.y)
        
        # 3. Apply Differential Privacy (Laplace noise)
        local_v_weights, local_v_bias = model.get_params()
        noise_w = np.random.laplace(0, noise_scale, size=local_v_weights.shape)
        noise_b = np.random.laplace(0, noise_scale)
        
        return local_v_weights + noise_w, local_v_bias + noise_b

class Aggregator:
    def __init__(self, n_features):
        self.global_weights = np.zeros(n_features)
        self.global_bias = 0.0
        self.version = 0
        self.history = []

    def aggregate(self, client_params):
        # client_params is a list of tuples: (weights, bias)
        num_clients = len(client_params)
        
        # Simple Federated Averaging (FedAvg)
        sum_weights = np.zeros_like(self.global_weights)
        sum_bias = 0.0
        
        for weights, bias in client_params:
            sum_weights += weights
            sum_bias += bias
            
        self.global_weights = sum_weights / num_clients
        self.global_bias = sum_bias / num_clients
        self.version += 1
        
        return self.global_weights, self.global_bias

    def evaluate(self, X_test, y_test):
        model = CustomLogisticRegression(n_features=X_test.shape[1])
        model.set_params(self.global_weights, self.global_bias)
        predictions = model.predict(X_test)
        accuracy = float(np.mean(predictions == y_test))
        
        self.history.append({
            "version": self.version,
            "accuracy": accuracy
        })
        return accuracy
