"""Representations and methods of a social network."""

# grados de separacion(a: id, b: id) -> #saltos o sin camino

# usuarios a k saltos(u: id, k: int) -> # lista ids sin u

# cadena más sólida(a: id, b: id) -> lista de ids y medida solidez o sin camino

# red troncal() -> lista de amistades elegidas y peso total 

# sugerencias de amistad(u: id) -> lista de pares (id, amigos_en_comun)

# busqueda por prefijo(texto: str) -> lista de ids 

# ranking(k: int) -> k pares (id, número de amigos)

# actualizar red(u: user) -> new ranking sin rehacerlo todo

import user 
import utils 
import math
import heap
import trie
import avl 
import graph
import graph_algorithms


class SocialNetwork:
    def __init__(self):
        self.network_users = {}
        self.network_graph = graph.Graph()
        self.network_trie = trie.Trie()
        self.network_avl = avl.AVL()
        self._ml_model = None  # extra feature: cached Node2Vec vectors, None = not trained or stale

    def create_network(self, data_dict):
        # create users in users dictionary and in a new graph
        for row in utils.read_rows(data_dict['usuarios']):
            new_user = user.User(int(row['id']), row['nombre'], row['carrera'], int(row['semestre']))
            self.network_users[new_user.user_id] = new_user 
            self.network_graph.add_node(new_user.user_id)
            normalized_name = utils.normalize_string(new_user.name)
            self.network_trie.insert(normalized_name, new_user.user_id)
        
        for row in utils.read_rows(data_dict['amistades']):
            self.network_graph.add_edge(int(row['usuario_a']), int(row['usuario_b']), int(row['interacciones_mes']))
        
        for u in self.network_users:
            self.network_avl.insert((self.network_graph.degree(u), -u))
    
    def degrees_of_separation(self, a, b):
        """Minimum number of edges between two users"""
        distances = graph_algorithms.bfs(self.network_graph, a, b)
        return distances.get(b, None)
    
    def kth_degree_neighbors(self, u, k):
        """List of users within k edges"""
        distances = graph_algorithms.bfs(self.network_graph, u, max_depth= k)
        distances.pop(u, None)
        return distances
    
    def strongest_chain(self, a, b):
        """List of users and strenght measure of the chain that most strongly links users"""
        if not self.network_graph.has_node(a) or not self.network_graph.has_node(b):
            return None
        total_cost, path = graph_algorithms.dijkstra_path(self.network_graph, a, b, cost = graph_algorithms.strength_cost())
        if path is None:
            return None 
        else:
            return math.exp(-total_cost), path
    
    def backbone_network(self):
        """The minimum sets of friendships that bind together each connex component of the network"""
        return graph_algorithms.prim_trees(self.network_graph, cost = lambda u, v, w: -w)
    
    def suggest_friends(self, u):
        """List of friends of friends who are not friends of the users, by the number of friends in common"""        
        u_friends = self.network_graph.immediate_neighbors(u)
        
        # O(sum of deg(f))
        suggestions_by_user = {}
        for f in u_friends:
            for g in self.network_graph.immediate_neighbors(f):
                if g != u and g not in u_friends:
                    suggestions_by_user[g] = suggestions_by_user.get(g, 0) + 1
    
        # O(s + d)
        d = len(u_friends) 
        buckets = [[] for _ in range(d + 1)] 
        for g, count in suggestions_by_user.items():
            buckets[count].append(g)
    
        result = []
        for count in range(d, 0, -1):
            if buckets[count]:
                minheap = heap.MinHeap(buckets[count])  # O(b)
                while not minheap.is_empty():
                    result.append((minheap.pop(), count))  # O(log b) per pop
        return result
    

    def search_by_name_prefix(self, name_prefix):
        """List of users whose name starts with the prefix"""
        return self.network_trie.search_values_with_prefix(utils.normalize_string(name_prefix))
    
    def influence_ranking(self, k):
        """Ranking of the kth users with most friends"""
        return [(f, -u) for f, u in self.network_avl.largest(k)]
    
    def add_friendship(self, u1, u2, interactions):
        """Add a frienship to the network :)"""
        if u1 == u2 or not self.network_graph.has_node(u1) or not self.network_graph.has_node(u2) or interactions < 0:
            print("Make sure the input is valid")
            return False
        # if they were already friends, update the interactions
        if self.network_graph.has_edge(u1, u2):
            self.network_graph.add_edge(u1, u2, interactions)
        # if not, add the edge to the graph and update the avl 
        else:
            self.network_avl.delete((self.network_graph.degree(u1), -u1))
            self.network_avl.delete((self.network_graph.degree(u2), -u2))
            self.network_graph.add_edge(u1, u2, interactions)
            self.network_avl.insert((self.network_graph.degree(u1), -u1))
            self.network_avl.insert((self.network_graph.degree(u2), -u2))
        self._ml_model = None  # the network changed: retrain on the next ML request
        return True
    
    def remove_friendship(self, u1, u2):
        """Remove a friendship from the network :("""
        if self.network_graph.has_edge(u1, u2):
            self.network_avl.delete((self.network_graph.degree(u1), -u1))
            self.network_avl.delete((self.network_graph.degree(u2), -u2))
            self.network_graph.remove_edge(u1, u2)
            self.network_avl.insert((self.network_graph.degree(u1), -u1))
            self.network_avl.insert((self.network_graph.degree(u2), -u2))
            self._ml_model = None  # the network changed: retrain on the next ML request
            return True
        else:
            return False

    def suggest_friends_ml(self, u, k=10):
        if self.network_graph.degree(u) == 0:
            return None
        if self._ml_model is None:
            import ml_utils  # imported here so the rest of the demo doesn't need PyTorch
            Z, id_to_row, row_to_id = ml_utils.fit_full_network(self.network_users, self.network_graph)
            self._ml_model = (ml_utils.normalize_rows(Z), id_to_row, row_to_id)
        Zn, id_to_row, row_to_id = self._ml_model
        scores = Zn @ Zn[id_to_row[u]]  # cosine with every user: O(V * d)
        friends = self.network_graph.immediate_neighbors(u)
        candidates = [(-scores[row], row_to_id[row]) for row in range(len(row_to_id))
                    if row_to_id[row] != u and row_to_id[row] not in friends]
        candidates.sort()  # O(V log V)
        return [(v, float(-s)) for s, v in candidates[:k]]



