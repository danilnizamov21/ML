import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def split():
    df = pd.read_csv("CASP.csv")

    shuffle = df.sample(frac=1, random_state=21).reset_index(drop=True)

    X = shuffle.drop(columns=["RMSD"])
    y = shuffle["RMSD"]

    training_sample = int(len(shuffle) * 0.8)

    X_train = X[:training_sample]
    X_test = X[training_sample:]

    y_train = y[:training_sample]
    y_test = y[training_sample:]

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    return X_train, X_test, y_train, y_test


def polynomial(X_train, X_test, y_train, y_test):
    degrees = [1, 2, 3, 4]

    train_scores = []
    test_scores = []
    mse_scores = []

    for degree in degrees:
        model = make_pipeline(
            PolynomialFeatures(degree=degree, include_bias=False),
            StandardScaler(),
            LinearRegression(),
        )

        model.fit(X_train, y_train)

        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)

        train_mse = mean_squared_error(y_train, model.predict(X_train))
        test_mse = mean_squared_error(y_test, model.predict(X_test))

        train_scores.append(train_score)
        test_scores.append(test_score)
        mse_scores.append(test_mse)

        print(f"Степень полинома: {degree}")
        print(f"R2 на обучающей выборке: {train_score:.4f}")
        print(f"R2 на тестовой выборке: {test_score:.4f}")
        print(f"MSE на обучающей выборке: {train_mse:.4f}")
        print(f"MSE на тестовой выборке: {test_mse:.4f}")
        print()

    best_r2_index = test_scores.index(max(test_scores))
    best_mse_index = mse_scores.index(min(mse_scores))

    print("Оптимальная степень по R2:", degrees[best_r2_index])
    print("Оптимальный R2:", test_scores[best_r2_index])
    print("Оптимальная степень по MSE:", degrees[best_mse_index])
    print("Оптимальный MSE:", mse_scores[best_mse_index])

    plt.plot(degrees, train_scores, marker="o", label="Обучающая выборка")
    plt.plot(degrees, test_scores, marker="o", label="Тестовая выборка")

    plt.xlabel("Степень полинома")
    plt.ylabel("R2")
    plt.title("Полиномиальная регрессия")
    plt.xticks(degrees)
    plt.legend()
    plt.grid()
    plt.savefig("polynomial_regression.png", dpi=300, bbox_inches="tight")
    plt.show()


def regularization(X_train, X_test, y_train, y_test):
    alphas = [0.001, 0.01, 0.1, 1, 10, 100, 1000]

    train_scores = []
    test_scores = []
    mse_scores = []

    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

        model.fit(X_train, y_train)

        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)

        train_mse = mean_squared_error(y_train, model.predict(X_train))
        test_mse = mean_squared_error(y_test, model.predict(X_test))

        train_scores.append(train_score)
        test_scores.append(test_score)
        mse_scores.append(test_mse)

        print(f"Коэффициент регуляризации: {alpha}")
        print(f"R2 на обучающей выборке: {train_score:.4f}")
        print(f"R2 на тестовой выборке: {test_score:.4f}")
        print(f"MSE на обучающей выборке: {train_mse:.4f}")
        print(f"MSE на тестовой выборке: {test_mse:.4f}")
        print()

    best_index = test_scores.index(max(test_scores))
    best_mse_index = mse_scores.index(min(mse_scores))

    print("Лучший коэффициент регуляризации:", alphas[best_index])
    print("Оптимальный R2:", test_scores[best_index])
    print("Коэффициент с минимальным MSE:", alphas[best_mse_index])
    print("Оптимальный MSE:", mse_scores[best_mse_index])

    plt.plot(alphas, train_scores, marker="o", label="Обучающая выборка")
    plt.plot(alphas, test_scores, marker="o", label="Тестовая выборка")

    plt.xscale("log")
    plt.xlabel("Коэффициент регуляризации")
    plt.ylabel("R2")
    plt.title("Ridge-регрессия")
    plt.legend()
    plt.grid()
    plt.savefig("regularization.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split()

    polynomial(X_train, X_test, y_train, y_test)

    regularization(X_train, X_test, y_train, y_test)
