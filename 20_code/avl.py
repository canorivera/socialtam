"""AVL tree implementation."""

class AVL:

    class AVLNode:
        def __init__(self, key):
            self.key = key
            self.parent = None
            self.left = None
            self.right = None
            self.balance = 0  # height(right) - height(left)

        def __repr__(self):
            left = self.left.key if self.left else None
            right = self.right.key if self.right else None
            return f"AVLNode(key={self.key}, left={left}, right={right}, balance={self.balance})"

        def hang_left(self, node):
            self.left = node
            if node is not None:
                node.parent = self

        def hang_right(self, node):
            self.right = node
            if node is not None:
                node.parent = self

        def hang(self, node):
            """Hang node on the side its key belongs to."""
            if node is not None:
                if node.key < self.key:
                    self.left = node
                else:
                    self.right = node
                node.parent = self

    def __init__(self):
        self.root = None

    def contains(self, key):
        return self._find(key) is not None

    def _find(self, key):
        current = self.root
        while current is not None:
            if key == current.key:
                return current
            elif key < current.key:
                current = current.left
            else:
                current = current.right
        return None

    def is_empty(self):
        return self.root is None

    def height(self):
        return self._height(self.root)

    def _height(self, node):
        if node is None:
            return 0
        return 1 + max(self._height(node.left), self._height(node.right))

    def size(self):
        return self._size(self.root)

    def _size(self, node):
        if node is None:
            return 0
        return 1 + self._size(node.left) + self._size(node.right)

    def clear(self):
        self.root = None

    def insert(self, key):
        # 1) insert as a plain BST leaf
        current = self._insert_leaf(key)
        if current is None:
            return  # already in the tree

        # 2) walk up updating balance factors
        while current is not self.root:
            parent = current.parent
            if current is parent.left:
                parent.balance -= 1
            else:
                parent.balance += 1

            if parent.balance == 0:
                # subtree height did not change: done
                break
            elif parent.balance in (2, -2):
                # 3) unbalanced: rotate and stop
                self._rotate(parent)
                break
            else:
                # balance is 1 or -1: height grew, keep going up
                current = parent

    def _insert_leaf(self, key):
        if self.root is None:
            self.root = AVL.AVLNode(key)
            return self.root

        parent = None
        current = self.root
        while current is not None:
            if key == current.key:
                return None
            parent = current
            if key > current.key:
                current = current.right
            else:
                current = current.left

        new = AVL.AVLNode(key)
        if key > parent.key:
            parent.hang_right(new)
        else:
            parent.hang_left(new)
        return new

    def insert_many(self, keys):
        for key in keys:
            self.insert(key)

    def delete(self, key):
        # 1) find the node
        node = self._find(key)
        if node is None:
            return  # not in the tree

        # 2) if it has two children, copy in the key of its in-order successor
        #    (smallest key on its right) and delete the successor instead,
        #    which has at most one child
        if node.left is not None and node.right is not None:
            successor = node.right
            while successor.left is not None:
                successor = successor.left
            node.key = successor.key
            node = successor

        # 3) unlink the node: its only child (or None) takes its place
        child = node.left if node.left is not None else node.right
        parent = node.parent
        if parent is None:
            self.root = child
            if child is not None:
                child.parent = None
            return

        from_left = node is parent.left
        if from_left:
            parent.hang_left(child)
        else:
            parent.hang_right(child)

        # 4) walk up updating balance factors;
        #    parent's subtree on side `from_left` just got 1 shorter
        while parent is not None:
            if from_left:
                parent.balance += 1
            else:
                parent.balance -= 1

            if parent.balance in (1, -1):
                # was 0: the other side still holds the height: done
                break

            if parent.balance in (2, -2):
                sibling = parent.right if parent.balance == 2 else parent.left
                sibling_was_balanced = sibling.balance == 0
                parent = self._rotate(parent)
                if sibling_was_balanced:
                    # the rotation kept the subtree's height: done
                    break

            # balance is 0 now: this subtree got 1 shorter, tell the node above
            above = parent.parent
            if above is not None:
                from_left = parent is above.left
            parent = above

    def _rotate(self, alpha):
        """alpha is the node whose balance is 2 or -2.
        Returns the new root of the rotated subtree."""
        parent = alpha.parent

        if alpha.balance == -2:
            beta = alpha.left

            if beta.balance <= 0:
                # left-left
                b = beta.right
                alpha.hang_left(b)
                beta.hang_right(alpha)

                if beta.balance == -1:
                    beta.balance = 0
                    alpha.balance = 0
                else:  # beta.balance == 0 (only happens on delete)
                    beta.balance = 1
                    alpha.balance = -1
                new_root = beta
            else:
                # left-right
                gamma = beta.right
                b = gamma.left
                c = gamma.right

                beta.hang_right(b)
                alpha.hang_left(c)
                gamma.hang_left(beta)
                gamma.hang_right(alpha)

                if gamma.balance == 0:
                    beta.balance = 0
                    alpha.balance = 0
                elif gamma.balance == -1:
                    beta.balance = 0
                    alpha.balance = 1
                else:  # gamma.balance == 1
                    beta.balance = -1
                    alpha.balance = 0
                gamma.balance = 0
                new_root = gamma
        else:  # alpha.balance == 2
            beta = alpha.right

            if beta.balance >= 0:
                # right-right
                b = beta.left
                alpha.hang_right(b)
                beta.hang_left(alpha)

                if beta.balance == 1:
                    beta.balance = 0
                    alpha.balance = 0
                else:  # beta.balance == 0 (only happens on delete)
                    beta.balance = -1
                    alpha.balance = 1
                new_root = beta
            else:
                # right-left
                gamma = beta.left
                b = gamma.left
                c = gamma.right

                alpha.hang_right(b)
                beta.hang_left(c)
                gamma.hang_left(alpha)
                gamma.hang_right(beta)

                if gamma.balance == 0:
                    alpha.balance = 0
                    beta.balance = 0
                elif gamma.balance == 1:
                    alpha.balance = -1
                    beta.balance = 0
                else:  # gamma.balance == -1
                    alpha.balance = 0
                    beta.balance = 1
                gamma.balance = 0
                new_root = gamma

        # the rotated subtree takes alpha's place in the tree
        if parent is None:
            self.root = new_root
            new_root.parent = None
        else:
            parent.hang(new_root)
        return new_root

    def largest(self, k):
        """The k largest keys, biggest first."""
        result = []
        self._reverse_in_order(self.root, k, result)
        return result

    def _reverse_in_order(self, node, k, result):
        # right subtree first = biggest keys first
        if node is None or len(result) >= k:
            return
        self._reverse_in_order(node.right, k, result)
        if len(result) < k:
            result.append(node.key)
        self._reverse_in_order(node.left, k, result)
