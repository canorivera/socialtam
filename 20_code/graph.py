"""Graph and UserGraph classes."""

class Graph:
    """Graph class."""
    def __init__(self) -> None:
        self._adjancency_list = {}
    
    def nodes(self):
        return self._adjancency_list
    
    def has_node(self, node):
        return node in self._adjancency_list
    
    def add_node(self, node):
        """Add a node to the graph."""
        if node not in self._adjancency_list:
            self._adjancency_list[node] = {}
    
    def has_edge(self, node1, node2):
        return node1 in self._adjancency_list and node2 in self._adjancency_list[node1]
    
    def add_edge(self, node1, node2, weight):
        """Add an edge to the graph"""
        self._adjancency_list[node1][node2] = weight
        self._adjancency_list[node2][node1] = weight
    
    def remove_edge(self, node1, node2):
        """Remove an edge to the graph"""
        self._adjancency_list[node1].pop(node2, None)
        self._adjancency_list[node2].pop(node1, None)
    
    def edge_weight(self, node1, node2):
        """Get weight of an edge"""
        if self.has_edge(node1, node2):
            return self._adjancency_list[node1][node2]
        else:
            return None
    
    def degree(self, node):
        """Get degree of a node"""
        return len(self._adjancency_list[node])
    
    def immediate_neighbors(self, node):
        """Get all of the adjacent nodes of a node"""
        return self._adjancency_list[node].keys()
