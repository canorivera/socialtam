"""Implementation of graph algorithms."""

import heap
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

def dijkstra(G, start_node, target = None, cost = None):
    if cost is None: 
        cost = lambda u, v, w: w
    
    distance = {start_node: 0}
    parent = {start_node: None}
    done = set()
    mh = heap.MinHeap([(0, start_node)])
        
    while not mh.is_empty():
        current_cost, current_node = mh.pop()
        if current_node in done:
            continue
        done.add(current_node)
        
        if current_node == target:
            break
        
        for neighbor in G.immediate_neighbors(current_node):
            if neighbor in done:
                continue
            next_cost = cost(current_node, neighbor, G.edge_weight(current_node,neighbor))
            
            total_cost = current_cost + next_cost
            
            if neighbor not in distance or total_cost < distance[neighbor]:
                distance[neighbor] = total_cost
                parent[neighbor] = current_node
                mh.push((total_cost, neighbor))
    return distance, parent
    
def path_to(parent, target):
    if target not in parent:
        return None
    path = []
    while target is not None:
        path.append(target)
        target = parent[target]
    path.reverse()
    return path

def dijkstra_path(G, start_node, target, cost = None):
    distance, parent = dijkstra(G, start_node, target, cost)
    path = path_to(parent, target)
    if path is None:
        return math.inf, None
    else:
        return distance[target], path

def max_weight(G):
    m = 0
    for u in G.nodes():
        for v in G.immediate_neighbors(u):
            m = max(m, G.edge_weight(u,v))
    return m 

def strength_cost(max_w):
    return lambda u, v, w: -math.log((w + 1)/(max_w + 1))
