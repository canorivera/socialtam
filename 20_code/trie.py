"""Trie implementation."""

class Trie:
    
    class TrieNode: 
        def __init__(self):
            self.nodes: dict = {}
            self.values: list = []
    
    def __init__(self):
        self.root: Trie.TrieNode = Trie.TrieNode()
    
    def insert(self, key: str, value) -> None:
        current: Trie.TrieNode = self.root
        current.values.append(value)
        
        for letter in key:
            if letter not in current.nodes:
                current.nodes[letter] = Trie.TrieNode()
            current = current.nodes[letter]
            current.values.append(value)
    
    def search_values_with_prefix(self, prefix: str) -> list:
        current: Trie.TrieNode = self.root
        
        for letter in prefix:
            if letter not in current.nodes:
                return []
            current = current.nodes[letter]
        
        return list(current.values)
