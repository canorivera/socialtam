"""Implementation of graph algorithms."""

import graph 
import math 

def dfs():
    raise NotImplementedError

def bfs(G, start_node, target = None, max_depth = math.inf):
    """Traverse the graph in amplitude. Return the number of steps needed to reach is node."""
    if not G.has_node(start_node):
        return {}
    
    visited = {start_node: 0}
    queue = [start_node]
    idx = 0
    depth = 0
    
    while idx < len(queue) and target not in visited:
        current = queue[idx]
        idx += 1
        
        if visited[current] >= max_depth:
            break
        
        for neighbor in G.immediate_neighbors(current):
            if neighbor not in visited:
                queue.append(neighbor)
                visited[neighbor] = visited[current] + 1
    
    return visited

def prim():
    raise NotImplementedError

def djisktra():
    raise NotImplementedError