class Graph:
    def __init__(self) -> None:
        self.adjacency_list: dict[str, dict[str, float]] = {}
    
    def __getitem__(self, node: str) -> dict[str, float]:
        return self.adjacency_list[node]
    
    def __setitem__(self, node: str, neighbors: dict[str, float]):
        self.adjacency_list[node] = neighbors
    
    def read_nodes() -> None:
        return 

if __name__ == "__main__":
    