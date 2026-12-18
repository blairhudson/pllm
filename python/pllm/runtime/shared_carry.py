"""Public schedule for the exact hybrid borrow reduction."""

from collections.abc import Iterator


def carry_tree_schedule(
    operation_id: str, shape: tuple[int, ...], high_bits: int,
) -> Iterator[tuple[str, tuple[int, ...]]]:
    """One lane batch per level, with the low borrow as the leftmost constant."""
    nodes = high_bits + 1
    level = 0
    while nodes > 1:
        pairs = nodes // 2
        # Leaf pairs need one product since public z relates G to P. After
        # that, only the leftmost pair needs one product (its lower map is
        # constant). An unpaired tail is forwarded intact.
        products = pairs if level == 0 else 2 * pairs - 1
        yield f"{operation_id}.carry.tree.{level}", (products, *shape)
        nodes -= pairs
        level += 1
