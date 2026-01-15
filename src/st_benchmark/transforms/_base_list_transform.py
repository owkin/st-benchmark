"""Base class to concatenate transform methods."""

from st_benchmark.core import BaseTransform


class ListTransform(BaseTransform):
    """Basic clas to concatenate transform methods of already trained transforms.

    Parameters
    ----------
    list_transform : list(BaseTransform)
        list of transform methods to concatenate.
    """

    def __init__(self, list_transform: list[BaseTransform]) -> None:
        super().__init__()
        self.list_transform = list_transform

    def transform(self, batch):
        for transform in self.list_transform:
            batch = transform.transform(batch)
        return batch
