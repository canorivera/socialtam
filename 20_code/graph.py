import user
import utils
import pandas

class Graph:
    def __init__(self, is_directed) -> None:
        self.adjacency_list = {}
        self.directed = is_directed 
    
    def __getitem__(self, node):
        return self.adjacency_list[node]
    
    def __setitem__(self, node, neighbors):
        self.adjacency_list[node] = neighbors
    
    def read_nodes() -> None:
        return 

if __name__ == "__main__":
    
    print()