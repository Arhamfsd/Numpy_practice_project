import numpy as np
import random
import matplotlib.pyplot as plt

class lr:
    def __init__(self):
        self.x, self.y=self.dataset()

        self.w=np.random.randint(3,10)
        self.b=np.random.randint(3,10)





    """
    def dataset():
        x = np.arange(0, 20)  # [0, 1, 2, ..., 19]

        noise = np.random.normal(
            loc=0.0,  # mean = 0
            scale=1.0,  # noise strength (std dev)
            size=len(x)
        )

        y = 2 * x + noise  # true relationship + noise

        return x, y
    """
    def dataset(self):
        random.seed(42)
        x=[]
        y=[]

        for i in range(0,50):
            x.append(i)
            noise = random.uniform(-1.0, 1.0)
            y.append(i*2+noise)

        x_array=np.array(x)
        y_array=np.array(y)

        return x_array,y_array



    def train(self):

        splitratio=0.8
        splitindex=int(len(self.x)*splitratio)
        x_train=self.x[:splitindex]
        y_train=self.y[:splitindex]
        x_test=self.x[splitindex:]
        y_test=self.y[splitindex:]


        for i in range(5000):

            yhat=self.forward_pass(x_train)
            #print(y_train[:5])
            #print(yhat[:5])
            #print()
            difference=(yhat-y_train)
            #print(difference[:5])
            error=difference*x_train
            #print(error.sum())
            gradw=error.sum()/len(y_train)
            gradb=difference.sum()/len(y_train)

            self.w=self.w-0.001*gradw
            self.b=self.b-0.001*gradb
            #print(self.w)
            #print()

        yhat_test=self.forward_pass(x_test)
        plt.scatter(x_test, y_test, label="True Test Data")  # actual test points
        plt.plot(x_test, yhat_test, color="red", label="Predictions")  # predicted line
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title("Test Set Predictions")
        plt.legend()
        plt.show()


    def forward_pass(self,x_train):
        output=x_train*self.w+self.b
        return output



obj=lr()
obj.train()