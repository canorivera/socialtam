"""Helpers for the Graph ML extra feature: preparing the data, training Node2Vec, and scoring
the predictions.

Data (first section):
- Users have arbitrary integer ids; PyTorch needs rows 0..n-1, so we keep an id <-> row mapping.
- Friendships are split into train / validation / test, plus the friendships of a few
  "cold-start" users who lose all their friendships (they play new users).
- The model may only ever see the training friendships (otherwise it would learn the answers).

Node2Vec (second section): one vector per user, learned from the friendships only.

Scores and AUC (third section):
- Both methods (common friends, Node2Vec) give one score per pair of users, so the same AUC
  applies to both.
"""
import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import Node2Vec

import graph


# ---------------------------------------------------------------------------
# Data: ids to rows, PyG tensors, and the train / validation / test split
# ---------------------------------------------------------------------------

def index_users(network_users):
    """Map user ids to consecutive rows (sorted by id) and back."""
    row_to_id = sorted(network_users)
    id_to_row = {user_id: row for row, user_id in enumerate(row_to_id)}
    return id_to_row, row_to_id


def pair(a, b):
    """A friendship or candidate pair, always stored with the smaller id first."""
    return (a, b) if a < b else (b, a)


def friendship_list(G):
    """Every friendship of G once, as (a, b, interactions) with a < b, sorted."""
    friendships = []
    for a in G.nodes():
        for b in G.immediate_neighbors(a):
            if a < b:
                friendships.append((a, b, G.edge_weight(a, b)))
    friendships.sort()
    return friendships


def build_graph(user_ids, friendships):
    """A new Graph with every user (even without friends) and the given (a, b, w) friendships."""
    G = graph.Graph()
    for u in user_ids:
        G.add_node(u)
    for a, b, w in friendships:
        G.add_edge(a, b, w)
    return G


def edges_to_tensors(friendships, id_to_row):
    """PyG format: edge_index of shape (2, 2E) with both directions of every friendship,
    and edge_attr of shape (2E, 1) with log(1 + interactions)."""
    sources, targets, attrs = [], [], []
    for a, b, w in friendships:
        ra, rb = id_to_row[a], id_to_row[b]
        strength = math.log1p(w)
        sources += [ra, rb]
        targets += [rb, ra]
        attrs += [strength, strength]
    edge_index = torch.tensor([sources, targets], dtype=torch.long).reshape(2, -1)
    edge_attr = torch.tensor(attrs, dtype=torch.float).reshape(-1, 1)
    return edge_index, edge_attr


@dataclass
class LinkSplit:
    """Everything one experiment needs. Friendships are (a, b, w); candidate pairs are (a, b)."""
    train_graph: graph.Graph   # all users, training friendships only
    train: list                # friendships the model can see
    val: list                  # hidden, used to choose settings
    test: list                 # hidden, reported once
    cold: list                 # all friendships of the cold-start users (hidden)
    cold_users: list           # users who lost every friendship
    val_neg: list              # random non-friend pairs, same size as val
    test_neg: list             # random non-friend pairs, same size as test
    cold_neg: list             # (cold user, random non-friend) pairs, same size as cold


def _sample_non_friends(G, users, n, rng, anchors=None):
    """n distinct pairs that are not friends in G (the full graph) and not a user with themself.
    With anchors, the first element of each pair is drawn from anchors (used for cold-start users)."""
    chosen = set()
    max_pairs = len(users) * (len(users) - 1) // 2 - len(friendship_list(G))
    n = min(n, max_pairs)
    while len(chosen) < n:
        a = rng.choice(anchors) if anchors else rng.choice(users)
        b = rng.choice(users)
        if a != b and not G.has_edge(a, b):
            chosen.add(pair(a, b))
    return sorted(chosen)


def split_friendships(G, n_cold=10, val=0.1, test=0.1, seed=0):
    """Split the friendships of G.

    1. n_cold random users with at least one friend lose all their friendships (capped at 10% of
       the users, so small datasets such as `pequeno` keep a usable training graph).
    2. The remaining friendships are shuffled and split into val / test / train.
    3. Negatives are sampled from pairs that are not friends in the full graph.
    The same seed always gives the same split.
    """
    rng = random.Random(seed)
    users = sorted(G.nodes())
    with_friends = [u for u in users if G.degree(u) > 0]
    n_cold = min(n_cold, max(1, len(users) // 10), len(with_friends))
    cold_users = sorted(rng.sample(with_friends, n_cold))
    cold_set = set(cold_users)

    all_friendships = friendship_list(G)
    cold = [f for f in all_friendships if f[0] in cold_set or f[1] in cold_set]
    rest = [f for f in all_friendships if f[0] not in cold_set and f[1] not in cold_set]
    rng.shuffle(rest)
    n_val, n_test = round(val * len(rest)), round(test * len(rest))
    val_f = sorted(rest[:n_val])
    test_f = sorted(rest[n_val:n_val + n_test])
    train_f = sorted(rest[n_val + n_test:])

    return LinkSplit(
        train_graph=build_graph(users, train_f),
        train=train_f,
        val=val_f,
        test=test_f,
        cold=sorted(cold),
        cold_users=cold_users,
        val_neg=_sample_non_friends(G, users, len(val_f), rng),
        test_neg=_sample_non_friends(G, users, len(test_f), rng),
        cold_neg=_sample_non_friends(G, users, len(cold), rng, anchors=cold_users),
    )


def check_split(G, split):
    """Assertions that make leakage impossible to miss. Raises AssertionError if something is wrong."""
    T = split.train_graph
    assert set(T.nodes()) == set(G.nodes()), "the training graph must keep every user"
    for name in ("val", "test", "cold"):
        for a, b, _ in getattr(split, name):
            assert G.has_edge(a, b), f"{name}: ({a}, {b}) is not a real friendship"
            assert not T.has_edge(a, b), f"leakage: {name} friendship ({a}, {b}) is in the training graph"
    for u in split.cold_users:
        assert T.degree(u) == 0, f"cold-start user {u} still has training friendships"
    for name in ("val_neg", "test_neg", "cold_neg"):
        for a, b in getattr(split, name):
            assert a != b and not G.has_edge(a, b), f"{name}: ({a}, {b}) is a friendship or a self-pair"
    for a, b in split.cold_neg:
        assert a in split.cold_users or b in split.cold_users, "cold negatives must involve a cold user"
    parts = [pair(a, b) for part in (split.train, split.val, split.test, split.cold) for a, b, _ in part]
    assert len(parts) == len(set(parts)), "a friendship appears in two parts"
    assert set(parts) == {pair(a, b) for a, b, _ in friendship_list(G)}, "the parts must add up to all friendships"


# ---------------------------------------------------------------------------
# Node2Vec: one vector per user, learned from random walks over the friendships
# ---------------------------------------------------------------------------

# PyG's Node2Vec does the random walks and the skip-gram with negative sampling.
# Settings used by the demo (menu option 10). epochs is the value the validation set picked in
# benchmark.py.
NODE2VEC_DEFAULTS = dict(dim=32, walk_length=20, context_size=10, walks_per_node=10,
                         num_negative_samples=1, epochs=3, lr=0.05, batch_size=128)


def _vectors(model, has_friends):
    """Current vectors, with zero rows for users who never appear in a walk."""
    model.eval()
    with torch.no_grad():
        Z = model().detach().clone()
    model.train()
    Z[~has_friends] = 0.0
    return Z


def train_node2vec(edge_index, num_users, dim=32, walk_length=20, context_size=10, walks_per_node=10,
                   num_negative_samples=1, epochs=3, lr=0.05, batch_size=128, seed=0, val_score=None):
    """Train Node2Vec (p = q = 1) on the friendships in edge_index (both directions).

    val_score(Z) -> float, optional: if given, it is called after every epoch and the vectors of
    the best epoch are returned (a simple form of early stopping on the validation set).

    Returns (Z, info): Z is a (num_users x dim) tensor, with zero rows for users who have no
    friendship in edge_index; info has the per-epoch "losses", "val_scores" and the "best_epoch".
    """
    torch.manual_seed(seed)
    model = Node2Vec(edge_index, embedding_dim=dim, walk_length=walk_length, context_size=context_size,
                     walks_per_node=walks_per_node, num_negative_samples=num_negative_samples,
                     p=1.0, q=1.0, num_nodes=num_users, sparse=True)
    loader = model.loader(batch_size=batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=lr)
    has_friends = torch.zeros(num_users, dtype=torch.bool)
    has_friends[edge_index[0]] = True

    losses, val_scores = [], []
    best_Z, best_epoch, best_score = None, epochs, None
    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        for pos_rw, neg_rw in loader:   # pos_rw: pieces of real walks; neg_rw: random "fake walks"
            optimizer.zero_grad()
            loss = model.loss(pos_rw, neg_rw)
            loss.backward()               # gradients of the loss (computed by PyTorch)
            optimizer.step()              # nudge the vectors to lower the loss
            total += loss.item()
        losses.append(total / len(loader))
        if val_score is not None:
            Z = _vectors(model, has_friends)
            score = val_score(Z)
            val_scores.append(score)
            if best_score is None or score > best_score:
                best_Z, best_epoch, best_score = Z, epoch, score

    if best_Z is None:
        best_Z = _vectors(model, has_friends)
    return best_Z, {"losses": losses, "val_scores": val_scores, "best_epoch": best_epoch}


def fit_full_network(network_users, network_graph, seed=0, **settings):
    """Train on every current friendship (used by the demo, not by the experiment).
    Returns (Z as a numpy array, id_to_row, row_to_id)."""
    id_to_row, row_to_id = index_users(network_users)
    edge_index, _ = edges_to_tensors(friendship_list(network_graph), id_to_row)
    params = {**NODE2VEC_DEFAULTS, **settings}
    Z, _ = train_node2vec(edge_index, len(row_to_id), seed=seed, **params)
    return Z.numpy(), id_to_row, row_to_id


# ---------------------------------------------------------------------------
# Scores and AUC
# ---------------------------------------------------------------------------

def common_friends_pairs(G, pairs):
    """Common friends of each (a, b) pair: O(min(deg a, deg b)) per pair, looping over the smaller set."""
    scores = []
    for a, b in pairs:
        small, large = (a, b) if G.degree(a) <= G.degree(b) else (b, a)
        large_friends = G.immediate_neighbors(large)  # dict keys: O(1) membership test
        scores.append(sum(1 for f in G.immediate_neighbors(small) if f in large_friends))
    return np.array(scores, dtype=float)


def cosine_pairs(Zn, pairs, id_to_row):
    """Cosine similarity of each pair, given row-normalized embeddings Zn (numpy, n x d)."""
    rows_a = [id_to_row[a] for a, _ in pairs]
    rows_b = [id_to_row[b] for _, b in pairs]
    return np.sum(Zn[rows_a] * Zn[rows_b], axis=1)


def normalize_rows(Z):
    """Divide every row by its length; rows of zeros stay zeros (their cosine with anyone is 0)."""
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    return np.divide(Z, norms, out=np.zeros_like(Z), where=norms > 0)


def auc(pos_scores, neg_scores):
    """AUC of positives (label 1) against negatives (label 0): the probability that a random
    positive scores higher than a random negative (0.5 = coin flip, 1.0 = perfect)."""
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    scores = np.concatenate([pos_scores, neg_scores])
    return roc_auc_score(labels, scores)
