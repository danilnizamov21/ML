import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AffinityPropagation, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

data1 = pd.read_csv("data/a1_va3.csv")
data2 = pd.read_csv("data/a2_va3.csv")
data3 = pd.read_csv("data/a3_va3.csv")

data = pd.concat([data1, data2, data3], ignore_index=True)

X = data.drop("Phase", axis=1)
Y = data["Phase"]

print("Размер матрицы признаков:", X.shape)
print("Размер массива классов:", Y.shape)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


def evaluate_clustering(X, labels, true_labels):
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        silhouette = np.nan
    else:
        try:
            silhouette = silhouette_score(X, labels, random_state=42)
        except ValueError:
            silhouette = np.nan

    ari = adjusted_rand_score(true_labels, labels)

    return silhouette, ari


def print_cluster_distribution(labels, top_n=10):
    unique, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)

    print(f"  Всего кластеров: {len(unique)}")

    for i in order[:top_n]:
        print(f"  Кластер {unique[i]}: {counts[i]} объектов")

    if len(unique) > top_n:
        print(f"  ... и ещё {len(unique) - top_n} кластеров")

    n_singletons = int((counts == 1).sum())
    print(f"  Синглтонов (кластеров из 1 объекта): {n_singletons}")


results = []
cluster_labels = {}
best_labels = {}

print("\n========== K-Means ==========")

for k in range(2, 11):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)

    labels = model.fit_predict(X_scaled)

    silhouette, ari = evaluate_clustering(X_scaled, labels, Y)

    results.append(
        {
            "Algorithm": "K-Means",
            "Parameters": f"k={k}",
            "Clusters": len(np.unique(labels)),
            "Silhouette": silhouette,
            "ARI": ari,
        }
    )

    cluster_labels[f"K-Means k={k}"] = labels

    if not np.isnan(silhouette):
        if (
            "K-Means" not in best_labels
            or silhouette > best_labels["K-Means"]["Silhouette"]
        ):
            best_labels["K-Means"] = {
                "Labels": labels.copy(),
                "Parameters": f"k={k}",
                "Silhouette": silhouette,
                "ARI": ari,
            }

    print(f"K={k} | Silhouette={silhouette:.4f} | ARI={ari:.4f}")

print("\n========== Agglomerative Clustering (ward) ==========")

for k in range(2, 11):
    model = AgglomerativeClustering(n_clusters=k, linkage="ward")

    labels = model.fit_predict(X_scaled)

    silhouette, ari = evaluate_clustering(X_scaled, labels, Y)

    results.append(
        {
            "Algorithm": "Agglomerative",
            "Parameters": f"linkage=ward, k={k}",
            "Clusters": len(np.unique(labels)),
            "Silhouette": silhouette,
            "ARI": ari,
        }
    )

    cluster_labels[f"Agglomerative ward k={k}"] = labels

    if not np.isnan(silhouette):
        if (
            "Agglomerative" not in best_labels
            or silhouette > best_labels["Agglomerative"]["Silhouette"]
        ):
            best_labels["Agglomerative"] = {
                "Labels": labels.copy(),
                "Parameters": f"linkage=ward, k={k}",
                "Silhouette": silhouette,
                "ARI": ari,
            }

    print(f"Linkage=ward, K={k} | Silhouette={silhouette:.4f} | ARI={ari:.4f}")


print("\n========== Affinity Propagation ==========")

damping_values = [0.8, 0.85, 0.9]

for damping in damping_values:
    model = AffinityPropagation(
        damping=damping, max_iter=200, convergence_iter=15, random_state=42
    )

    labels = model.fit_predict(X_scaled)

    silhouette, ari = evaluate_clustering(X_scaled, labels, Y)

    results.append(
        {
            "Algorithm": "Affinity Propagation",
            "Parameters": f"damping={damping}",
            "Clusters": len(np.unique(labels)),
            "Silhouette": silhouette,
            "ARI": ari,
        }
    )

    cluster_labels[f"Affinity Propagation damping={damping}"] = labels

    if not np.isnan(silhouette):
        if (
            "Affinity Propagation" not in best_labels
            or silhouette > best_labels["Affinity Propagation"]["Silhouette"]
        ):
            best_labels["Affinity Propagation"] = {
                "Labels": labels.copy(),
                "Parameters": f"damping={damping}",
                "Silhouette": silhouette,
                "ARI": ari,
            }

    print(
        f"Damping={damping} | "
        f"Clusters={len(np.unique(labels))} | "
        f"Silhouette={silhouette:.4f} | "
        f"ARI={ari:.4f}"
    )


results_df = pd.DataFrame(results)

print("\n========== Общая таблица результатов ==========")

print(
    results_df.sort_values(
        by="Silhouette", ascending=False, na_position="last"
    ).to_string(index=False)
)

print("\n========== Лучшие параметры алгоритмов ==========")

for algorithm, result in best_labels.items():
    print(f"\nАлгоритм: {algorithm}")
    print("Параметры:", result["Parameters"])
    print("Количество кластеров:", len(np.unique(result["Labels"])))
    print("Silhouette Score:", round(result["Silhouette"], 4))
    print("ARI:", round(result["ARI"], 4))

    print("\nРаспределение объектов по кластерам:")
    print_cluster_distribution(result["Labels"])

valid_results = results_df.dropna(subset=["ARI"])

if not valid_results.empty:
    best_overall = valid_results.loc[valid_results["ARI"].idxmax()]

    print("\n========== Лучший результат по ARI ==========")

    print("Алгоритм:", best_overall["Algorithm"])
    print("Параметры:", best_overall["Parameters"])
    print("Silhouette Score:", round(best_overall["Silhouette"], 4))
    print("ARI:", round(best_overall["ARI"], 4))


print("\n========== PCA визуализация ==========")

pca = PCA(n_components=2, random_state=42)

X_pca = pca.fit_transform(X_scaled)

print(
    "Объясненная дисперсия PCA:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%",
)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (algorithm, result) in zip(axes, best_labels.items()):
    labels = result["Labels"]

    ax.scatter(
        X_pca[:, 0], X_pca[:, 1], c=labels, cmap="nipy_spectral", s=10, alpha=0.7
    )

    ax.set_title(f"{algorithm}\nSilhouette={result['Silhouette']:.4f}")

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")

plt.tight_layout()

plt.savefig("pca_clustering.png", dpi=300, bbox_inches="tight")

plt.show()


results_df.to_csv("clustering_results.csv", index=False)

print("\nРезультаты сохранены в clustering_results.csv")
print("Графики сохранены в PNG-файлы.")
