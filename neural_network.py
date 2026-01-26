
import numpy as np
import random
import matplotlib.pyplot as plt

class ann:
    def __init__(self):
        self.x, self.y=self.dataset()

        self.w1=np.random.randint(-3,3,(1,3))*0.1
        self.b1=np.random.randint(-3,3,(1,3))*0.1
        self.w2 = np.random.randint(-3, 3, (3,3))*0.1
        self.b2 = np.random.randint(-3, 3,(1,3))*0.1
        self.w3 = np.random.randint(-3, 3, (3,1))*0.1
        self.b3 = np.random.randint(-3, 3,(1,1))*0.1
    def dataset(self):
        random.seed(42)

        x=np.arange(0,50,0.2)

        y=x**2+random.uniform(-2,2)
        x=x/x.argmax()
        y=y/y.argmax()

        return x,y

    def train(self):
        splitratio = 0.8
        splitindex = int(len(self.x) * splitratio)

        x_train = self.x[:splitindex]
        y_train = self.y[:splitindex]
        x_test = self.x[splitindex:]
        y_test = self.y[splitindex:]

        lr = 0.1
        N = len(x_train)

        for i in range(500):

            a1, a2, yhat = self.forward_pass(x_train)

            y_train = y_train.reshape(-1, 1)
            delta3 = (yhat - y_train) * (1 - yhat ** 2)

            gradW3 = (a2.T @ delta3) / N
            gradb3 = np.sum(delta3, axis=0, keepdims=True) / N


            delta2 = (delta3 @ self.w3.T) * (1 - a2 ** 2)
            gradW2 = (a1.T @ delta2) / N
            gradb2 = np.sum(delta2, axis=0, keepdims=True) / N


            delta1 = (delta2 @ self.w2.T) * (1 - a1 ** 2)
            gradW1 = (x_train.T @ delta1) / N
            gradb1 = np.sum(delta1, axis=0, keepdims=True) / N

            self.w3 = self.w3 -lr * gradW3
            self.b3 = self.b3 -lr * gradb3

            self.w2 = self.w2-lr * gradW2
            self.b2 = self.b2-lr * gradb2

            self.w1 = self.w1-lr * gradW1
            self.b1 = self.b1-lr * gradb1

        _, _, yhat_test = self.forward_pass(x_test)

        plt.scatter(x_test, y_test, label="True Test Data")
        plt.plot(x_test, yhat_test, color="red", label="Predictions")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title("Test Set Predictions")
        plt.legend()
        plt.show()

    def forward_pass(self,x_train):
        x_train = x_train.reshape(-1, 1)
        h1=x_train @ self.w1+self.b1
        a1=self.__tanh(h1)
        h2=a1 @ self.w2+self.b2
        a2=self.__tanh(h2)
        h3=a2 @ self.w3+self.b3
        output=self.__tanh(h3)
        return a1,a2,output

    def __tanh(self,x):
        #return (np.exp(x)-np.exp(-x))/(np.exp(x)+np.exp(-x))
        return np.tanh(x)
obj=ann()
obj.train()