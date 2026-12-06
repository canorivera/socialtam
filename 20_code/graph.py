import user
import utils

class Graph:
    def __init__(self, is_directed = False) -> None:
        self.adjacency_list = {}
        self.directed = is_directed 
    
    #def __getitem__(self, node):
    #    return self.adjacency_list[node]
    
    #def __setitem__(self, node, neighbors):
    #    self.adjacency_list[node] = neighbors
    
    def neighbors(self, node):
        return [n for n in self.adjacency_list[node]]

class UserGraph(Graph):
    def __init__(self, is_directed = False):
        super().__init__(is_directed)
        self.users = {}
    
    def set_users(self):
        for row in utils.read_rows(utils.get_csvs()['usuarios']):
            new_user = user.User(int(row[0]), row[1], row[2], int(row[3]))
            self.adjacency_list[new_user.id] = {}
            self.users[new_user.id] = new_user
    
    def set_friendships(self):
        for row in utils.read_rows(utils.get_csvs()['amistades']):
            self.adjacency_list[int(row[0])][int(row[1])] = int(row[2])
            self.adjacency_list[int(row[1])][int(row[0])] = int(row[2])

