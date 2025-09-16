import numpy as np
from keras.datasets import mnist

# Load data
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train.reshape(-1, 28*28)/255.0, x_test.reshape(-1, 28*28)/255.0
y_train_oh = np.eye(10)[y_train]
y_test_oh = np.eye(10)[y_test]

# Initialize weights
W1, b1 = np.random.randn(784, 128)*0.01, np.zeros((1,128))
W2, b2 = np.random.randn(128, 10)*0.01, np.zeros((1,10))

def relu(z): return np.maximum(0, z)
def softmax(z): return np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)

# Training loop
lr, epochs = 0.01, 10
for epoch in range(epochs):
    # Forward
    z1, a1 = x_train @ W1 + b1, relu(x_train @ W1 + b1)
    z2, a2 = a1 @ W2 + b2, softmax(a1 @ W2 + b2)
    
    # Loss
    loss = -np.mean(np.sum(y_train_oh * np.log(a2+1e-8), axis=1))
    
    # Backprop
    dz2 = a2 - y_train_oh
    dW2, db2 = a1.T @ dz2 / len(x_train), np.mean(dz2, axis=0, keepdims=True)
    da1 = dz2 @ W2.T
    dz1 = da1 * (a1 > 0)
    dW1, db1 = x_train.T @ dz1 / len(x_train), np.mean(dz1, axis=0, keepdims=True)
    
    # Update
    W1 -= lr*dW1; b1 -= lr*db1
    W2 -= lr*dW2; b2 -= lr*db2
    
    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")

# Test accuracy
a1 = relu(x_test @ W1 + b1)
a2 = softmax(a1 @ W2 + b2)
acc = np.mean(np.argmax(a2, axis=1) == y_test)
print("Test Accuracy (Scratch):", acc)
