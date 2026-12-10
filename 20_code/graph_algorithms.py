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

def prim(G, cost = None):
    if cost is None:
        cost = lambda u, v, w: w 
    
    mh = heap.MinHeap()
    done = set()
    distance = {}
    parent = {}
    root = {}
    
    for node in G.nodes():
        if node not in done:
            start_node = node 
            mh.push((0, start_node))
    
            distance[start_node] = 0
            parent[start_node] = None
            root[start_node] = start_node
            
            while not mh.is_empty():
                _, current_node = mh.pop()
                if current_node in done:
                    continue
                
                done.add(current_node)
                
                for neighbor in G.immediate_neighbors(current_node):
                    if neighbor in done:
                        continue
                    
                    next_cost = cost(current_node, neighbor, G.edge_weight(current_node, neighbor))
                    
                    if neighbor not in distance or next_cost < distance[neighbor]:
                        distance[neighbor] = next_cost
                        parent[neighbor] = current_node
                        root[neighbor] = start_node
                        mh.push((next_cost, neighbor))
    return distance, parent, root

def prim_trees(G, cost = None):
    distance, parent, root = prim(G, cost)
    
    trees = {}
    for v in parent:
        r = root[v]
        if r not in trees:
            trees[r] = {"friendships": [], "weight": 0}
        if parent[v] is not None:
            w = G.edge_weight(parent[v], v)
            trees[r]["friendships"].append((parent[v], v, w))
            trees[r]["weight"] += w

    total = 0
    for r in trees:
        total += trees[r]["weight"]
    return trees, total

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

def strength_cost():
    return lambda u, v, w: -math.log(-math.expm1(-(w + 1) / 30))
