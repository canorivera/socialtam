"""Representations and methods of a social network."""

class SocialNetwork:
    def __init__(self):
        pass
    
    def degrees_of_separation(self, a, b):
        """Minimum number of edges between two users"""
        raise NotImplementedError
    
    def kth_degree_neighbors(self, u, k):
        """List of users within k edges"""
        raise NotImplementedError
    
    def strongest_chain(self, a, b):
        """List of users and strenght measure of the chain that most strongly links users"""
        raise NotImplementedError
    
    def backbone_network(self, g):
        """The minimum sets of friendships that bind together each connex component of the network"""
        raise NotImplementedError
    
    def suggest_friends(self, u):
        """List of friends of friends who are not friends of the users, by the number of friends in common"""
        raise NotImplementedError
    
    def search_by_name_prefix(self, name_prefix):
        """List of users whose name starts with the prefix"""
        raise NotImplementedError
    
    def influence_ranking(self, k):
        """Ranking of the kth users with most friends"""
        return NotImplementedError
    
    def add_friendship(self, u1, u2, interactions):
        """Add a frienship to the network :("""
        return NotImplementedError
    
    def remove_friendship(self, u1, u2):
        """Remove a friendship from the network :)"""

if __name__ == "__main__":
    sn = SocialNetwork()
    print(sn.degrees_of_separation(1,1))