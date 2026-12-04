import numpy as np
import matplotlib.pyplot as plt

def plot_data(x: np.ndarray, y: np.ndarray, y_model: np.ndarray, n_epochs: int):

    fig, ax = plt.subplots(1, 1)

    ax.plot(x, y, label="Sin(x)", color="tab:blue")
    ax.plot(x, y_model, label="Model", color="tab:red")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{n_epochs} epochs model vs sin(x)", fontweight="bold")

    ax.legend()
    plt.show()

    fig.savefig("plot.png", format="png")

