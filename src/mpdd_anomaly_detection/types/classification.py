from dataclasses import dataclass


@dataclass
class Classification:
    """Classification container.

    :ivar category: (int) category id
    :ivar categories: (list[str]) list of categories to index
    """

    category: int
    categories: list[str]

    @property
    def category_str(self) -> str:
        """Return category as string, indexing category.

        :return: (str) of category
        :raises: ValueError if out-of-bounds
        """
        return self.categories[self.category]
