# gradient_methods.py
"""Volume 2: Gradient Descent Methods.
<Name>
<Class>
<Date>
"""

import numpy as np
from scipy import linalg as la
from scipy import optimize as opt
from matplotlib import pyplot as plt

# Problem 1
def steepest_descent(f, Df, x0, tol=1e-5, maxiter=100):
    """Compute the minimizer of f using the exact method of steepest descent.

    Parameters:
        f (function): The objective function. Accepts a NumPy array of shape
            (n,) and returns a float.
        Df (function): The first derivative of f. Accepts and returns a NumPy
            array of shape (n,).
        x0 ((n,) ndarray): The initial guess.
        tol (float): The stopping tolerance.
        maxiter (int): The maximum number of iterations to compute.

    Returns:
        ((n,) ndarray): The approximate minimum of f.
        (bool): Whether or not the algorithm converged.
        (int): The number of iterations computed.
    """
    
    xk = np.array(x0, dtype=float)

    for k in range(maxiter):
        derivative = Df(xk)
        #if very small then return
        if np.linalg.norm(derivative) < tol:
            return xk, True, k


        next = lambda a: f(xk - a * derivative)
        #this gets the min from that function
        min = opt.minimize_scalar(next)

        alpha_k = min.x

        xk = xk - alpha_k * derivative
    return xk, False, maxiter
        
        




# Problem 2
def conjugate_gradient(Q, b, x0, tol=1e-4):
    """Solve the linear system Qx = b with the conjugate gradient algorithm.

    Parameters:
        Q ((n,n) ndarray): A positive-definite square matrix.
        b ((n, ) ndarray): The right-hand side of the linear system.
        x0 ((n,) ndarray): An initial guess for the solution to Qx = b.
        tol (float): The convergence tolerance.

    Returns:
        ((n,) ndarray): The solution to the linear system Qx = b.
        (bool): Whether or not the algorithm converged.
        (int): The number of iterations computed.
    """
    xk = np.array(x0, dtype=float)
    #alorithm
    rk = Q @ x0 - b
    dk = -rk
    k = 0
    n = len(b)
    while la.norm(rk) >= tol and k < n:
        alpha_k = (rk @ rk) / (dk @ (Q @ dk))
        
        xk = xk + alpha_k * dk
        
        rk_new = rk + alpha_k * (Q @ dk)
        beta_k = (rk_new @ rk_new) / (rk @ rk)
        dk = -rk_new + beta_k * dk
        rk = rk_new
        
        k += 1
    converged = la.norm(rk) < tol
    return xk, converged, k



# Problem 3
def nonlinear_conjugate_gradient(f, df, x0, tol=1e-5, maxiter=100):
    """Compute the minimizer of f using the nonlinear conjugate gradient
    algorithm.

    Parameters:
        f (function): The objective function. Accepts a NumPy array of shape
            (n,) and returns a float.
        Df (function): The first derivative of f. Accepts and returns a NumPy
            array of shape (n,).
        x0 ((n,) ndarray): The initial guess.
        tol (float): The stopping tolerance.
        maxiter (int): The maximum number of iterations to compute.

    Returns:
        ((n,) ndarray): The approximate minimum of f.
        (bool): Whether or not the algorithm converged.
        (int): The number of iterations computed.
    """
    xk = np.array(x0, dtype=float)
    rk = -df(xk).T
    dk = rk.copy()

    ##algorithm for finding conjugate gradient
    k =0

    while la.norm(rk) >= tol and k < maxiter:
        rk_old = rk.copy()

        
        rk = -df(xk)
        if k > 0:
            beta = (rk @ rk) / (rk_old @ rk_old)
            dk = rk + beta * dk
        else:
            dk = rk.copy()


        phi = lambda alpha: f(xk + alpha * dk)
        alpha = opt.minimize_scalar(phi).x

        
        xk = xk + alpha * dk

        k += 1

    converged = la.norm(rk) < tol

    return xk, converged, k

        



#prob 4
def prob4(filename="linregression.txt",
          x0=np.array([-3482258, 15, 0, -2, -1, 0, 1829])):
    """Use conjugate_gradient() to solve the linear regression problem with
    the data from the given file, the given initial guess, and the default
    tolerance. Return the solution to the corresponding Normal Equations.
    """

    #looking at equaitons
    data = np.loadtxt(filename)
    y = data[:, 0]
    X = data[:, 1:]

    m = X.shape[0]
    X = np.column_stack((np.ones(m), X))

    A = X.T @ X
    b = X.T @ y

    beta = conjugate_gradient(A, b, x0)

    return beta
    
    


# Problem 5
class LogisticRegression1D:
    """Binary logistic regression classifier for one-dimensional data."""

    def fit(self, x, y, guess):
        """Choose the optimal beta values by minimizing the negative log
        likelihood function, given data and outcome labels.

        Parameters:
            x ((n,) ndarray): An array of n predictor variables.
            y ((n,) ndarray): An array of n outcome variables.
            guess (array): Initial guess for beta.
        """
        #following algorithm
        def neg_log(guess, x, y):
                b0, b1 = guess
                z = b0 + b1 * x
                return np.sum(np.log(1 + np.exp(z)) - y * z)
            
        
        beta_opt = opt.fmin_cg(neg_log, guess, args=(x, y))
        self.beta0 = beta_opt[0]
        self.beta1 = beta_opt[1]
        return neg_log

    def predict(self, x):
        """Calculate the probability of an unlabeled predictor variable
        having an outcome of 1.

        Parameters:
            x (float): a predictor variable with an unknown label.
        """
        #rest of it
        z = self.beta0 + self.beta1 * x
        return 1 / (1 + np.exp(-z))


# Problem 6
def prob6(filename="challenger.npy", guess=np.array([20., -1.])):
    """Return the probability of O-ring damage at 31 degrees Farenheit.
    Additionally, plot the logistic curve through the challenger data
    on the interval [30, 100].

    Parameters:
        filename (str): The file to perform logistic regression on.
                        Defaults to "challenger.npy"
        guess (array): The initial guess for beta.
                        Defaults to [20., -1.]
                        
    Returns:
        probability (float): the predicted probability (according to this model) 
                                of O-ring damage on the day the shuttle was launched, 
                                given that it was 31 degrees F
    """
    #getting data and then using prob 5 to help us
    data = np.load(filename)
    temp = data[:, 0]
    binary_damage = data[:, 1]

    instance = LogisticRegression1D()

    instance.fit(temp, binary_damage, guess)
    prob = instance.predict(31)

    x_vals = np.linspace(30, 100, 400)
    y_vals = instance.predict(x_vals)

    plt.scatter(temp, binary_damage, label='Data')
    plt.plot(x_vals, y_vals, label="logistic curve")

    plt.xlabel("temp")
    plt.ylabel("damage probability")
    plt.title("Damage probability graph for challenger")
    plt.legend()
    plt.savefig("prob6.png")

    return prob


def Df(x):
    return np.array([
        4*x[0]**3,
        4*x[1]**3,
        4*x[2]**3
    ])
if __name__ == "__main__":
    f = lambda x: x[0]**4 + x[1]**4 + x[2]**4
    x0 = np.array([1.0, -1.0, 2.0])
    print(steepest_descent(f, Df, x0, tol=1e-5, maxiter=100))
    print(prob4())

    print(prob6())
