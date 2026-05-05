class DictList(dict):
    """A dictionnary of lists of same size. Dictionnary items can be
    accessed using `.` notation and list items using `[]` notation.

    Example:
        >>> d = DictList({"a": [[1, 2], [3, 4]], "b": [[5], [6]]})
        >>> d.a
        [[1, 2], [3, 4]]
        >>> d[0]
        DictList({"a": [1, 2], "b": [5]})
    """

    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__

    def __len__(self):
        return len(next(iter(dict.values(self))))

    def __getitem__(self, index):
        # Convert numpy arrays to appropriate type for indexing
        import numpy as np
        import torch

        result = {}
        for key, value in dict.items(self):
            if isinstance(index, np.ndarray):
                # For lists, convert index to list and use list comprehension
                if isinstance(value, list):
                    result[key] = [value[i] for i in index]
                # For tensors, convert index to torch tensor
                elif isinstance(value, torch.Tensor):
                    result[key] = value[torch.from_numpy(index).long()]
                else:
                    # Fallback: try direct indexing
                    result[key] = value[index]
            else:
                # Direct indexing for scalars and other types
                result[key] = value[index]

        return DictList(result)

    def __setitem__(self, index, d):
        for key, value in d.items():
            dict.__getitem__(self, key)[index] = value