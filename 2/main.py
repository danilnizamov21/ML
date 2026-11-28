import matplotlib.pyplot as plt
import numpy as np
import pandas


def generate_values():
    x1 = np.linspace(-5, 5, num=450)
    x2 = np.linspace(-5, 5, num=450)
    y = np.cos(x1) / (1 + np.exp(-2 * x2))

    data = {"x1": x1, "x2": x2, "y": y}
    frame = pandas.DataFrame(data)
    frame.to_csv("frame.csv", index=False, encoding="utf-8")


def draw_graphic(dtf, y_x):
    plt.figure(figsize=(8, 5))
    plt.plot(dtf, y_x)
    plt.scatter(dtf[::15], y_x[::15], color="red", label="Точки")
    plt.xlabel("Ось X")
    plt.ylabel("Ось Y")
    plt.show()


def get_min_max_avg(dtf):
    print(f"СРЕДНЕЕ:\n {dtf.mean()}")
    print(f"МИНИМАЛЬНОЕ:\n {dtf.min()}")
    print(f"МАКСИМАЛЬНОЕ:\n {dtf.max()}")


def filter_and_save(dtf, x1_c, x2_c):
    filtered = dtf[(dtf["x1"] < x1_c) | (dtf["x2"] < x2_c)]
    filtered.to_csv("filtered.csv", index=False)


def draw_3d_graphic():
    X1_grid, X2_grid = np.meshgrid(np.linspace(-5, 5, 450), np.linspace(-5, 5, 450))
    Y_grid = np.cos(X1_grid) / (1 + np.exp(-2 * X2_grid))

    fig_3d = plt.figure(figsize=(10, 7))
    ax = fig_3d.add_subplot(projection="3d")
    surf = ax.plot_surface(X1_grid, X2_grid, Y_grid, cmap="viridis", edgecolor="none")
    fig_3d.colorbar(surf, shrink=0.5, aspect=5)

    ax.set_title("3D график функции y(x1, x2)")
    ax.set_xlabel("Ось X1")
    ax.set_ylabel("Ось X2")
    ax.set_zlabel("Ось Y")

    plt.show()


def main():

    generate_values()

    data_frame = pandas.read_csv("frame.csv")
    x1_const = data_frame["x1"].mean()
    x2_const = data_frame["x2"].mean()
    y_x1 = np.cos(data_frame["x1"]) / (1 + np.exp(-2 * x2_const))
    y_x2 = np.cos(x1_const) / (1 + np.exp(-2 * data_frame["x2"]))

    draw_graphic(data_frame["x1"], y_x1)
    draw_graphic(data_frame["x2"], y_x2)

    get_min_max_avg(data_frame)

    filter_and_save(data_frame, x1_const, x2_const)

    draw_3d_graphic()


if __name__ == "__main__":
    main()
