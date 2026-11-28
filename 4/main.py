import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.io import arff

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

BASE_DIR = Path(__file__).resolve().parent
path = BASE_DIR / "messidor_features.arff"

records, meta = arff.loadarff(path)
data = pd.DataFrame(records)

data["Class"] = data["Class"].apply(
    lambda value: int(value.decode()) if isinstance(value, bytes) else int(value)
)

print("Количество строк:", len(data))
print("Количество признаков:", len(data.columns) - 1)
print("Распределение по классам:", data["Class"].value_counts().to_dict())


def split_data(data):
    feature_names = data.columns.drop("Class").tolist()
    group_ids = data.groupby(feature_names, sort=False).ngroup().to_numpy()

    groups = np.unique(group_ids)
    rng = np.random.default_rng(42)
    rng.shuffle(groups)

    n_train = int(len(groups) * 0.6)
    n_val = int(len(groups) * 0.8)

    train = data.loc[np.isin(group_ids, groups[:n_train])].copy()
    val = data.loc[np.isin(group_ids, groups[n_train:n_val])].copy()
    test = data.loc[np.isin(group_ids, groups[n_val:])].copy()

    return train, val, test


train, val, test = split_data(data)

print(
    f"\nОбучающая выборка: {len(train)}"
    f"\nВалидационная выборка: {len(val)}"
    f"\nТестовая выборка: {len(test)}"
)

x_train = train.drop(columns=["Class"])
y_train = train["Class"]

x_val = val.drop(columns=["Class"])
y_val = val["Class"]

x_test = test.drop(columns=["Class"])
y_test = test["Class"]

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_val_scaled = scaler.transform(x_val)
x_test_scaled = scaler.transform(x_test)


def evaluate_on_train_val(model):
    model.fit(x_train_scaled, y_train)

    train_accuracy = accuracy_score(y_train, model.predict(x_train_scaled))

    val_accuracy = accuracy_score(y_val, model.predict(x_val_scaled))

    return train_accuracy, val_accuracy


def plot_scores(
    values, train_scores, val_scores, xlabel, title, filename, logarithmic=False
):
    plt.figure(figsize=(10, 6))

    plt.plot(values, train_scores, marker="o", label="Обучающая выборка")
    plt.plot(values, val_scores, marker="o", label="Валидационная выборка")

    if logarithmic:
        plt.xscale("log")

    plt.xlabel(xlabel)
    plt.ylabel("Точность")
    plt.title(title)
    plt.ylim(0, 1.02)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    save_path = BASE_DIR / filename
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"График сохранен: {save_path}")

    plt.close()


print("\n========== PERCEPTRON ==========")

p_rates = [0.001, 0.01, 0.1, 1.0]
p_r_train = []
p_r_val = []

for rate in p_rates:
    model = Perceptron(
        eta0=rate, penalty="l2", alpha=0.0001, max_iter=1000, random_state=42
    )

    score_train, score_val = evaluate_on_train_val(model)

    p_r_train.append(score_train)
    p_r_val.append(score_val)

    print(
        f"Скорость обучения={rate}: "
        f"обучающая={score_train:.4f}, "
        f"валидационная={score_val:.4f}"
    )

best_p_rate = p_rates[int(np.argmax(p_r_val))]

plot_scores(
    p_rates,
    p_r_train,
    p_r_val,
    "Скорость обучения eta0",
    "Perceptron: точность и скорость обучения",
    "01_perceptron_rate.png",
    True,
)


p_alphas = [0.00001, 0.0001, 0.001, 0.01]
p_a_train = []
p_a_val = []

for alpha in p_alphas:
    model = Perceptron(
        eta0=best_p_rate, penalty="l2", alpha=alpha, max_iter=1000, random_state=42
    )

    score_train, score_val = evaluate_on_train_val(model)

    p_a_train.append(score_train)
    p_a_val.append(score_val)

    print(
        f"Регуляризация={alpha}: "
        f"обучающая={score_train:.4f}, "
        f"валидационная={score_val:.4f}"
    )

best_p_alpha = p_alphas[int(np.argmax(p_a_val))]

plot_scores(
    p_alphas,
    p_a_train,
    p_a_val,
    "Регуляризация alpha",
    "Perceptron: точность и регуляризация",
    "02_perceptron_alpha.png",
    True,
)


print("\n========== MLPCLASSIFIER ==========")


def make_mlp(rate=0.001, alpha=0.0001, solver="adam"):
    return MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        learning_rate_init=rate,
        alpha=alpha,
        solver=solver,
        max_iter=200,
        n_iter_no_change=15,
        random_state=42,
    )


m_rates = [0.0001, 0.001, 0.01]
m_r_train = []
m_r_val = []

for rate in m_rates:
    model = make_mlp(rate=rate)

    score_train, score_val = evaluate_on_train_val(model)

    m_r_train.append(score_train)
    m_r_val.append(score_val)

    print(
        f"Скорость обучения={rate}: "
        f"обучающая={score_train:.4f}, "
        f"валидационная={score_val:.4f}"
    )

best_m_rate = m_rates[int(np.argmax(m_r_val))]

plot_scores(
    m_rates,
    m_r_train,
    m_r_val,
    "Скорость обучения",
    "MLP: точность и скорость обучения",
    "03_mlp_rate.png",
    True,
)


m_alphas = [0.00001, 0.0001, 0.001, 0.01]
m_a_train = []
m_a_val = []

for alpha in m_alphas:
    model = make_mlp(rate=best_m_rate, alpha=alpha)

    score_train, score_val = evaluate_on_train_val(model)

    m_a_train.append(score_train)
    m_a_val.append(score_val)

    print(
        f"Регуляризация={alpha}: "
        f"обучающая={score_train:.4f}, "
        f"валидационная={score_val:.4f}"
    )

best_m_alpha = m_alphas[int(np.argmax(m_a_val))]

plot_scores(
    m_alphas,
    m_a_train,
    m_a_val,
    "Регуляризация alpha",
    "MLP: точность и регуляризация",
    "04_mlp_alpha.png",
    True,
)


m_solvers = ["adam", "sgd", "lbfgs"]
m_s_train = []
m_s_val = []

for solver in m_solvers:
    model = make_mlp(rate=best_m_rate, alpha=best_m_alpha, solver=solver)

    score_train, score_val = evaluate_on_train_val(model)

    m_s_train.append(score_train)
    m_s_val.append(score_val)

    print(
        f"Оптимизатор={solver}: "
        f"обучающая={score_train:.4f}, "
        f"валидационная={score_val:.4f}"
    )

best_solver = m_solvers[int(np.argmax(m_s_val))]

plot_scores(
    m_solvers,
    m_s_train,
    m_s_val,
    "Алгоритм оптимизации",
    "MLP: сравнение алгоритмов оптимизации",
    "05_mlp_solver.png",
)


print("\n========== ЛУЧШИЕ ПАРАМЕТРЫ ==========")

print("\nPerceptron:")
print("Скорость обучения:", best_p_rate)
print("Регуляризация:", best_p_alpha)

print("\nMLPClassifier:")
print("Скорость обучения:", best_m_rate)
print("Регуляризация:", best_m_alpha)
print("Алгоритм оптимизации:", best_solver)


print("\n========== ТЕСТИРОВАНИЕ ==========")

perceptron = Perceptron(
    eta0=best_p_rate, penalty="l2", alpha=best_p_alpha, max_iter=1000, random_state=42
)

perceptron.fit(x_train_scaled, y_train)

p_test_accuracy = accuracy_score(y_test, perceptron.predict(x_test_scaled))


mlp = make_mlp(rate=best_m_rate, alpha=best_m_alpha, solver=best_solver)

mlp.fit(x_train_scaled, y_train)

mlp_test_accuracy = accuracy_score(y_test, mlp.predict(x_test_scaled))


print(f"\nТочность Perceptron на тестовой выборке: {p_test_accuracy:.4f}")

print(f"Точность MLPClassifier на тестовой выборке: {mlp_test_accuracy:.4f}")

print("\nВсе эксперименты завершены.")
print("Графики сохранены в папке с программой.")
