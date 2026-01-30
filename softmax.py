import numpy as np

class SoftmaxRegression:
    
    def __init__(self, lr=0.001, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.classes = None
        self.class_to_idx = None
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.weights = np.zeros((n_features, n_classes))
        self.bias = np.zeros(n_classes)

        y_indices = np.array([self.class_to_idx[label] for label in y])
        
        for _ in range(self.n_iters):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._softmax(linear_model)
            
            y_one_hot = np.eye(n_classes)[y_indices]
            
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y_one_hot))
            db = (1 / n_samples) * np.sum(y_predicted - y_one_hot, axis=0)
            
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
    
    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self._softmax(linear_model)
        y_predicted_indices = np.argmax(y_predicted, axis=1)
        y_predicted_classes = np.array([self.classes[idx] for idx in y_predicted_indices])
        return y_predicted_classes
    
    def _softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)