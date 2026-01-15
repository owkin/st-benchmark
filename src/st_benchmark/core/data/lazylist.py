"""Class implemeting a lazy list. Computation is only performed when calling __getitem__.

Source: https://ouromoros.github.io/english/2018/12/17/implementing-lazy-list-in-python/
"""

from typing import Any, Callable


class LazyList(object):  # pylint: disable=R0205
    """List with lazy evaluation.

    This list is equivalent to [func(i) for in [0, 1, 2, ...]], where the function
    is computed only the first time __getitem__(i) is called.

    Parameters
    ----------
    func: Callable[[int], Any]
        Function that computes elements of the list.
    """

    def __init__(self, func: Callable[[int], Any]):
        self.func = func
        self.cache = {}

    def __getitem__(self, key):
        if key in self.cache:
            return self.cache[key]
        self._evaluate(key)
        return self.cache[key]

    def _evaluate(self, i):
        self.cache[i] = self.func(i)
