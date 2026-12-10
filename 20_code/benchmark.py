"""Time and evaluate complexity of algorithms, and evaluate the link prediction of the extra feature."""
import csv
import gc
import math
import platform
import random
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

import utils
import social_network
import graph_algorithms
import ml_utils

FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SEEDS = [0, 1, 2]
OUT_DIR = Path(__file__).resolve().parent.parent / "30_out" / "benchmark"

THEORY = {
    "create_network": "O(V log V + E)",
    "degrees_of_separation": "O(V + E)",
    "kth_degree_neighbors": "O(V + E)",
    "strongest_chain": "O((V + E) log V)",
    "backbone_network": "O((V + E) log V)",
    "suggest_friends": "O(sum deg(f) + s log s)",
    "search_by_name_prefix": "O(L + m)",
    "influence_ranking": "O(log V + k)",
    "add_remove_friendship": "O(log V)",
}

MENU_OPTION = {
    "create_network": "00",
    "degrees_of_separation": "01",
    "kth_degree_neighbors": "02",
    "strongest_chain": "03",
    "backbone_network": "04",
    "suggest_friends": "05",
    "search_by_name_prefix": "06",
    "influence_ranking": "07",
    "add_remove_friendship": "08_09",
}

PLOT_TITLE = {
    "create_network": "Creación de la red",
    "degrees_of_separation": "Grados de separación entre dos usuarios",
    "kth_degree_neighbors": "Vecinos de un usuario a k grados",
    "strongest_chain": "Cadena de amistad más sólida",
    "backbone_network": "Red troncal",
    "suggest_friends": "Sugerencias de amistades",
    "search_by_name_prefix": "Búsqueda de usuarios por prefijo",
    "influence_ranking": "Ranking de influencia",
    "add_remove_friendship": "Añadir y quitar amistad",
}

# x axis: the work measured for each call, written as the complexity it should follow
WORK_LABEL = {
    "create_network": r"$O(V \log V + E)$",
    "degrees_of_separation": r"$O(V + E)$",
    "kth_degree_neighbors": r"$O(V + E)$",
    "strongest_chain": r"$O((V + E) \log V)$",
    "backbone_network": r"$O((V + E) \log V)$",
    "suggest_friends": r"$O(\Sigma\, \deg(f) + s \log s)$",
    "search_by_name_prefix": r"$O(L + m)$",
    "influence_ranking": r"$O(\log V + k)$",
    "add_remove_friendship": r"$O(\log V)$",
}

# Link prediction (menu option 10), evaluated on the full network with the same SEEDS
LINK_OUT_DIR = OUT_DIR.parent / "link_prediction"
LINK_METRICS = ["test_auc", "cold_auc"]
NODE2VEC_MAX_EPOCHS = 6  # the epoch with the best validation AUC is kept
N_COLD = 10  # users who lose all their friendships, to play new users


def sample_csvs(users_rows, friendships_rows, fraction, rng, folder):
    """Write the induced subgraph of a random fraction of users as usuarios.csv and amistades.csv"""
    n = round(fraction * len(users_rows))
    chosen_rows = rng.sample(users_rows, n)
    chosen = {int(row['id']) for row in chosen_rows}
    kept_rows = [row for row in friendships_rows if int(row['usuario_a']) in chosen and int(row['usuario_b']) in chosen]

    csvs = {'usuarios': Path(folder) / "usuarios.csv", 'amistades': Path(folder) / "amistades.csv"}
    for name, rows, fieldnames in (('usuarios', chosen_rows, users_rows[0].keys()), ('amistades', kept_rows, friendships_rows[0].keys())):
        with open(csvs[name], "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(fieldnames))
            writer.writeheader()
            writer.writerows(rows)
    return csvs


def load_network(csvs):
    gc.disable()
    start = time.perf_counter()
    sn = social_network.SocialNetwork()
    sn.create_network(csvs)
    seconds = time.perf_counter() - start
    gc.enable()
    return sn, seconds


def time_calls(fn, inputs, batch=1):
    """Mean seconds per call for each input, timing batch calls together"""
    if not inputs:
        return []
    fn(*inputs[0])
    times = []
    gc.disable()
    try:
        for args in inputs:
            start = time.perf_counter()
            for _ in range(batch):
                fn(*args)
            times.append((time.perf_counter() - start) / batch)
    finally:
        gc.enable()
    return times


def components(G):
    seen = set()
    groups = []
    for u in G.nodes():
        if u not in seen:
            group = list(graph_algorithms.bfs(G, u))
            seen.update(group)
            groups.append(group)
    return groups


def bfs_work(G, u, reached, k):
    """Users reached plus the friendships scanned by bfs up to depth k"""
    return 1 + len(reached) + G.degree(u) + sum(G.degree(v) for v, d in reached.items() if d < k)


def non_friend_pairs(G, ids, n, rng):
    pairs = []
    for _ in range(20 * n):
        if len(pairs) == n:
            break
        a, b = rng.sample(ids, 2)
        if not G.has_edge(a, b):
            pairs.append((a, b))
    return pairs


def add_remove(sn, a, b):
    sn.add_friendship(a, b, 1)
    sn.remove_friendship(a, b)


def benchmark_network(sn, rng):
    """Rows (operation, input, work, seconds) for every operation on one network"""
    G = sn.network_graph
    ids = sorted(sn.network_users)
    V = len(ids)
    E = sum(G.degree(u) for u in ids) // 2
    log_v = math.log2(V)
    rows = []

    def record(operation, inputs, works, times):
        for args, work, seconds in zip(inputs, works, times):
            rows.append((operation, " ".join(str(a) for a in args), work, seconds))

    groups = components(G)
    group_of = {}
    for group in groups:
        group_size = (len(group), sum(G.degree(u) for u in group) // 2)
        for u in group:
            group_of[u] = group_size

    pairs = [tuple(rng.sample(ids, 2)) for _ in range(200)]
    works = [sum(group_of[a]) for a, b in pairs]
    record("degrees_of_separation", pairs, works, time_calls(sn.degrees_of_separation, pairs))

    for k in (1, 2, 3):
        inputs = [(u, k) for u in rng.choices(ids, k=200)]
        works = [bfs_work(G, u, sn.kth_degree_neighbors(u, k), k) for u, k in inputs]
        record(f"kth_degree_neighbors k={k}", inputs, works, time_calls(sn.kth_degree_neighbors, inputs))

    largest = max(groups, key=len)
    inputs = [(u, V) for u in rng.sample(largest, min(20, len(largest)))]
    works = [bfs_work(G, u, sn.kth_degree_neighbors(u, k), k) for u, k in inputs]
    record("kth_degree_neighbors k=V", inputs, works, time_calls(sn.kth_degree_neighbors, inputs))

    pairs = [tuple(rng.sample(ids, 2)) for _ in range(100)]
    works = [sum(group_of[a]) * math.log2(max(group_of[a][0], 2)) for a, b in pairs]
    record("strongest_chain", pairs, works, time_calls(sn.strongest_chain, pairs))

    inputs = [()] * 5
    record("backbone_network", inputs, [(V + E) * log_v] * len(inputs), time_calls(sn.backbone_network, inputs))

    with_friends = [u for u in ids if G.degree(u) > 0]
    inputs = [(u,) for u in rng.sample(with_friends, min(300, len(with_friends)))]
    works = []
    for (u,) in inputs:
        s = len(sn.suggest_friends(u))
        works.append(sum(G.degree(f) for f in G.immediate_neighbors(u)) + s * math.log2(max(s, 1)))
    record("suggest_friends", inputs, works, time_calls(sn.suggest_friends, inputs))

    names = [utils.normalize_string(sn.network_users[u].name) for u in ids]
    inputs = [(name[:rng.randint(1, 3)],) for name in rng.choices(names, k=300)]
    works = [len(p) + len(sn.search_by_name_prefix(p)) for (p,) in inputs]
    record("search_by_name_prefix", inputs, works, time_calls(sn.search_by_name_prefix, inputs, batch=20))

    for k, label in ((1, "1"), (10, "10"), (100, "100"), (V, "V")):
        inputs = [(k,)] * 50
        record(f"influence_ranking k={label}", inputs, [log_v + min(k, V)] * len(inputs), time_calls(sn.influence_ranking, inputs, batch=20))

    pairs = [(sn, a, b) for a, b in non_friend_pairs(G, ids, 200, rng)]
    times = time_calls(add_remove, pairs, batch=10)
    record("add_remove_friendship", [(a, b) for _, a, b in pairs], [log_v] * len(pairs), times)

    return V, E, rows


def fit(points):
    """Least squares line t = a + c * f, and its R squared"""
    n = len(points)
    mean_f = sum(f for f, t in points) / n
    mean_t = sum(t for f, t in points) / n
    var_f = sum((f - mean_f) ** 2 for f, t in points)
    if var_f == 0:
        return mean_t, math.nan, math.nan
    c = sum((f - mean_f) * (t - mean_t) for f, t in points) / var_f
    a = mean_t - c * mean_f
    total = sum((t - mean_t) ** 2 for f, t in points)
    residual = sum((t - a - c * f) ** 2 for f, t in points)
    return a, c, 1 - residual / total


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def summarize(raw_rows):
    """Mean work and mean seconds per (fraction, seed, operation)"""
    groups = {}
    for fraction, seed, V, E, operation, _, work, seconds in raw_rows:
        groups.setdefault((fraction, seed, V, E, operation), []).append((work, seconds))
    summary = []
    for (fraction, seed, V, E, operation), values in groups.items():
        n = len(values)
        summary.append((fraction, seed, V, E, operation, n, sum(w for w, s in values) / n, sum(s for w, s in values) / n))
    return summary


def plot(raw_rows):
    """One image per method: every timed call against its work, with the fitted line a + c * f"""
    methods = {}
    for row in raw_rows:
        methods.setdefault(row[4].split(" ")[0], {}).setdefault(row[4], []).append((row[6], row[7]))

    fits = {}
    for method, variants in methods.items():
        fig, ax = plt.subplots(figsize=(7, 5))
        for operation, points in variants.items():
            a, c, r2 = fit(points)
            fits[operation] = (a, c, r2)
            variant = operation[len(method):].strip().replace("=", " = ")
            label = f"{variant} (R² {r2:.2f})" if variant else f"llamadas medidas (R² {r2:.2f})"
            dots = ax.scatter([f for f, t in points], [t * 1000 for f, t in points], s=8, alpha=0.35, label=label)
            x_min = min(f for f, t in points)
            x_max = max(f for f, t in points)
            ax.plot([x_min, x_max], [(a + c * x_min) * 1000, (a + c * x_max) * 1000], color=dots.get_facecolor()[0][:3], linewidth=1.5)
        ax.set_title(PLOT_TITLE[method], fontsize=11)
        ax.set_xlabel(WORK_LABEL[method])
        ax.set_ylabel("ms por llamada")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{MENU_OPTION[method]}_{method}.png", dpi=150)
        plt.close(fig)

    return fits


def print_table(summary, fits):
    full = {}
    for fraction, seed, V, E, operation, n, work, seconds in summary:
        if fraction == 1.0:
            full.setdefault(operation, []).append(seconds)
    print(f"\n{'operation':32} {'complexity':26} {'mean ms (p = 100%)':>20} {'R2':>6}")
    for operation, times in full.items():
        method = operation.split(" ")[0]
        print(f"{operation:32} {THEORY[method]:26} {1000 * sum(times) / len(times):20.4f} {fits[operation][2]:6.2f}")


# ---------------------------------------------------------------------------
# Link prediction of the extra feature (menu option 10): common friends vs. Node2Vec.
# For each seed: split the friendships (ml_utils.split_friendships), train Node2Vec on the
# training friendships, keep the epoch with the best validation AUC, and score the test set
# and the cold-start users.
# ---------------------------------------------------------------------------

def link_prediction_metrics(pair_scores, split):
    """AUC of one method on the test set and on the cold-start users. pair_scores(pairs) -> array"""
    return {
        "test_auc": ml_utils.auc(pair_scores(split.test), pair_scores(split.test_neg)),
        "cold_auc": ml_utils.auc(pair_scores(split.cold), pair_scores(split.cold_neg)),
    }


def link_prediction_seed(sn, seed):
    """Metrics of every method for one split; also returns the Node2Vec training details and the split"""
    G = sn.network_graph
    split = ml_utils.split_friendships(G, n_cold=N_COLD, seed=seed)
    ml_utils.check_split(G, split)
    id_to_row, row_to_id = ml_utils.index_users(sn.network_users)
    T = split.train_graph
    to_pairs = lambda friendships: [(a, b) for a, b, *_ in friendships]

    def pairs_fn_cf(pairs):
        return ml_utils.common_friends_pairs(T, to_pairs(pairs))

    rows = {"Common friends": link_prediction_metrics(pairs_fn_cf, split)}

    # Node2Vec on the training friendships; the validation AUC picks the epoch to keep
    edge_index, _ = ml_utils.edges_to_tensors(split.train, id_to_row)
    val_pairs = to_pairs(split.val)

    def val_auc(Z):
        Zn = ml_utils.normalize_rows(Z.numpy())
        return ml_utils.auc(ml_utils.cosine_pairs(Zn, val_pairs, id_to_row),
                            ml_utils.cosine_pairs(Zn, split.val_neg, id_to_row))

    start = time.perf_counter()
    Z, info = ml_utils.train_node2vec(edge_index, len(row_to_id), epochs=NODE2VEC_MAX_EPOCHS, seed=seed, val_score=val_auc)
    seconds = time.perf_counter() - start
    losses, vals = info["losses"], info["val_scores"]
    print(f"  seed {seed}: loss {losses[0]:.3f} -> {losses[-1]:.3f}, val AUC by epoch "
          f"{' '.join(f'{v:.3f}' for v in vals)}; best epoch {info['best_epoch']} ({seconds:.1f} s total)")
    best = dict(Z=Z.numpy(), losses=losses, vals=vals, best_epoch=info["best_epoch"], seconds=seconds)
    Zn = ml_utils.normalize_rows(best["Z"])

    def pairs_fn_n2v(pairs):
        return ml_utils.cosine_pairs(Zn, to_pairs(pairs), id_to_row)

    rows["Node2Vec"] = link_prediction_metrics(pairs_fn_n2v, split)
    rows["Node2Vec"]["epoch"] = best["best_epoch"]
    return rows, best, split


def summarize_link_prediction(all_rows):
    """{method: {metric: (mean, std)}} over seeds"""
    summary = {}
    for method in all_rows[0]:
        summary[method] = {}
        for metric in LINK_METRICS:
            values = np.array([r[method][metric] for r in all_rows], dtype=float)
            summary[method][metric] = (np.nanmean(values), np.nanstd(values))
    return summary


def print_link_prediction_table(summary, n_seeds):
    headers = ["Method", "Test AUC", "Cold-start AUC"]
    print(f"\nLink prediction (mean +/- std over {n_seeds} seed(s))")
    print(" | ".join(f"{h:>16}" for h in headers))
    for method, metrics in summary.items():
        cells = [f"{method:>16}"] + [f"{m:.3f} +/- {s:.3f}".rjust(16) for m, s in (metrics[k] for k in LINK_METRICS)]
        print(" | ".join(cells))


def plot_link_prediction(out_dir, best0, network_users, row_to_id):
    """Node2Vec training curve and its vectors in 2-D, both for the first seed"""
    # Training loss and validation AUC per epoch
    epochs = range(1, len(best0["losses"]) + 1)
    fig, ax1 = plt.subplots(figsize=(6, 3.8))
    ax1.plot(epochs, best0["losses"], marker="o", color="tab:blue")
    ax1.set_xlabel("época")
    ax1.set_ylabel("pérdida de entrenamiento", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(epochs, best0["vals"], marker="s", color="tab:orange")
    ax2.set_ylabel("AUC de validación", color="tab:orange")
    ax2.axvline(best0["best_epoch"], color="gray", linestyle="--", linewidth=1)
    ax1.set_title("Entrenamiento de Node2Vec (línea punteada: época elegida)")
    fig.tight_layout()
    fig.savefig(out_dir / "node2vec_loss.png", dpi=150)
    plt.close(fig)

    # Node2Vec vectors in 2-D (PCA), colored by major; users without training friends left out
    Z = best0["Z"]
    keep = np.linalg.norm(Z, axis=1) > 0
    xy = PCA(n_components=2, random_state=0).fit_transform(Z[keep])
    majors = [network_users[row_to_id[r]].program for r in np.flatnonzero(keep)]
    colors = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(sorted(set(majors))):
        mask = np.array([m == name for m in majors])
        ax.scatter(xy[mask, 0], xy[mask, 1], s=6, color=colors(i % 20), label=name)
    ax.legend(markerscale=3, fontsize=7, loc="best")
    ax.set_title("Vectores de Node2Vec (PCA), coloreados por carrera")
    ax.set_xlabel("componente principal 1")
    ax.set_ylabel("componente principal 2")
    fig.tight_layout()
    fig.savefig(out_dir / "node2vec_pca_by_major.png", dpi=150)
    plt.close(fig)


def benchmark_link_prediction(sn, out_dir):
    """Run every seed on the full network, print the table, and write the CSV and plots to out_dir"""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows, best0 = [], None
    for seed in SEEDS:
        rows, best, split = link_prediction_seed(sn, seed)
        if best0 is None:
            best0 = best
            print(f"  split: train {len(split.train)}, val {len(split.val)}, test {len(split.test)}, "
                  f"cold-start users {len(split.cold_users)} with {len(split.cold)} friendships")
        all_rows.append(rows)

    summary = summarize_link_prediction(all_rows)
    print_link_prediction_table(summary, len(SEEDS))
    print("Node2Vec epoch kept per seed:", [r["Node2Vec"]["epoch"] for r in all_rows])

    csv_rows = [[seed, method, metrics.get("epoch", "")] + [f"{metrics[m]:.4f}" for m in LINK_METRICS]
                for seed, rows in zip(SEEDS, all_rows) for method, metrics in rows.items()]
    csv_rows += [["mean", method, ""] + [f"{metrics[m][0]:.4f}" for m in LINK_METRICS] for method, metrics in summary.items()]
    write_csv(out_dir / "link_prediction.csv", ["seed", "method", "best_epoch"] + LINK_METRICS, csv_rows)

    _, row_to_id = ml_utils.index_users(sn.network_users)
    plot_link_prediction(out_dir, best0, sn.network_users, row_to_id)


if __name__ == "__main__":
    cli_args = utils.parse_cli_args()
    csvs = utils.get_csvs(cli_args)
    users_rows = list(utils.read_rows(csvs['usuarios']))
    friendships_rows = list(utils.read_rows(csvs['amistades']))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Python {platform.python_version()} on {platform.platform()}, {platform.processor()}")

    raw_rows = []
    for fraction in FRACTIONS:
        for seed in SEEDS:
            rng = random.Random(seed * 100 + round(fraction * 10))
            with tempfile.TemporaryDirectory() as folder:
                sample = sample_csvs(users_rows, friendships_rows, fraction, rng, folder)
                sn, load_seconds = load_network(sample)
            V, E, rows = benchmark_network(sn, rng)
            raw_rows.append((fraction, seed, V, E, "create_network", "", V * math.log2(V) + E, load_seconds))
            raw_rows.extend((fraction, seed, V, E, *row) for row in rows)
            print(f"p = {fraction:.1f}, seed {seed}: V = {V}, E = {E}")

    summary = summarize(raw_rows)
    write_csv(OUT_DIR / "times_raw.csv", ["fraction", "seed", "V", "E", "operation", "input", "work", "seconds"], raw_rows)
    write_csv(OUT_DIR / "summary.csv", ["fraction", "seed", "V", "E", "operation", "queries", "mean_work", "mean_seconds"], summary)
    fits = plot(raw_rows)
    print_table(summary, fits)
    print(f"\nResults in {OUT_DIR}")

    print("\nLink prediction on the full network")
    sn, _ = load_network(csvs)
    link_dir = LINK_OUT_DIR / cli_args.data_path.resolve().name
    benchmark_link_prediction(sn, link_dir)
    print(f"\nResults in {link_dir}")
