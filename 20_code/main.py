import graph
from pprint import pprint



if __name__ == "__main__":
    u = graph.UserGraph()
    u.set_users()
    u.set_friendships()
    pprint(u.adjacency_list)
    