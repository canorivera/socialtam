"""Heap class"""

class Heap:
    def __init__(self, items=None):
        self._data = [None] + list(items) if items else [None]
        for i in range(len(self._data) // 2 , 0, -1):
            self._sift_down(i)
        
    def __len__(self):
        return len(self._data) - 1
    
    def is_empty(self):
        return len(self._data) < 2
    
    def contains(self, element):
        flag = False
        idx = 1
        while not flag and idx < len(self._data):
            if self._data[idx] == element:
                flag = True
            idx += 1
        return flag 
    
    def _swap(self, idx1, idx2):
        self._data[idx1], self._data[idx2] = self._data[idx2], self._data[idx1]
        
    def peek(self):
            if self.is_empty():
                raise IndexError("Empty heap")
            else:
                return self._data[1]
    
    def _higher_priority(self, a, b):
        raise NotImplementedError

    def _sift_up(self, idx):
        while idx > 1:
            parent_idx = idx >> 1
            if self._higher_priority(self._data[idx], self._data[parent_idx]):
                self._swap(idx, parent_idx)
                idx = parent_idx
            else:
                break

    def push(self, item):
        self._data.append(item)
        self._sift_up(len(self._data) - 1)

    def push_list(self, items):
        for item in items:
            self.push(item)

    def _sift_down(self, idx):
        last = len(self._data) - 1
        
        while idx << 1 <= last:
            min_idx = idx << 1
            right = min_idx + 1
            
            if right <= last and self._higher_priority(self._data[right], self._data[min_idx]):
                min_idx = right
            
            if(self._higher_priority(self._data[min_idx], self._data[idx])):
                self._swap(idx, min_idx)
                idx = min_idx
            else:
                break

    def pop(self):
        if self.is_empty():
            raise IndexError("Empty heap")
        
        top = self._data[1]
        
        last = self._data.pop()
        
        if not self.is_empty():
            self._data[1] = last
            self._sift_down(1)
        
        return top

class MinHeap(Heap):
    def _higher_priority(self, a, b):
        return a < b


class MaxHeap(Heap):
    def _higher_priority(self, a, b):
        return a > b
