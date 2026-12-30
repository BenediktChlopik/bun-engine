# Measured: rusting

- time: 2026-12-28T20:32:49+0100, commit 2fcb32f72
- cards before the start: 0, NVIDIA GeForce RTX 2060, 5747 MiB, 6144 MiB

| Setting | tok/s | reading tok/s | story | code | edit | reading a long prompt | behind a long prompt | drafts accepted | GiB read from disks | GiB swapped in | same answers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tuned | 35.4 | 273 | 34.7 | 36.0 | 35.5 |  |  |  | 12.5 | 0.1 | 0 of 4 as plain |
| plain | 35.9 | 454 | 36.4 | 36.6 | 34.6 |  |  |  | 8.3 | 0.5 | (to compare with) |
| kv q4 | 28.2 | 510 | 22.4 | 26.5 | 35.9 |  |  |  | 7.3 | 0.1 | (to compare with) |
| mtp 1 | 40.2 | 400 | 35.5 | 38.6 | 46.4 |  |  | 79 % | 12.0 | 0.1 | 1 of 4 as plain |
| context drafts | 31.3 | 409 | 32.7 | 31.7 | 29.5 |  |  | 44 % | 8.0 | 0.0 | 1 of 4 as plain |
| fast | 37.3 | 409 | 35.1 | 40.3 | 36.4 |  |  | 75 % | 12.7 | 0.2 | 0 of 4 as kv q4 |
| fast, bridge | 38.0 | 408 | 39.2 | 37.7 | 37.1 |  |  | 63 % | 9.2 | 0.0 | 0 of 4 as kv q4 |
| mtp 4 | 35.3 | 372 | 34.9 | 34.5 | 36.6 |  |  | 64 % | 13.5 | 0.1 | 0 of 4 as plain |
| mtp 4, specfit | 37.2 | 393 | 33.3 | 39.0 | 39.2 |  |  | 79 % | 11.2 | 0.1 | 0 of 4 as plain |

tok/s is the mean of a story, a program and an edit, 512 tokens each. Drafts do not change the model, so with temperature 0
the answers should match; where they do not, read them below (a near tie can be decided the other way, and the 4-bit KV
cache is not the same arithmetic as the full one). Much read from disks or swapped in: the PC's memory is what holds it back.
"reading a long prompt": tok/s and the tokens that were read. The first setting also fills the file cache. Values of "rusting tune", if it has run, hold in every setting.

Most in use on this PC during each setting, in GiB (RAM without the file cache; in brackets: before the start):

- tuned: RAM 3.6 (2.6), swap 5.8 (4.8)
- plain: RAM 3.5 (1.7), swap 5.8 (5.0)
- kv q4: RAM 3.4 (1.9), swap 5.6 (4.9)
- mtp 1: RAM 3.3 (1.8), swap 6.1 (5.0)
- context drafts: RAM 3.4 (1.7), swap 6.0 (5.0)
- fast: RAM 3.2 (1.7), swap 5.9 (5.0)
- fast, bridge: RAM 3.3 (1.8), swap 5.9 (5.0)
- mtp 4: RAM 3.4 (1.8), swap 5.8 (5.0)
- mtp 4, specfit: RAM 3.3 (1.9), swap 6.2 (5.0)

Time until the server answers, and what was read from the disks from the start to the end of each setting:

- tuned: 15 s, 21.6 GiB
- plain: 14 s, 16.6 GiB
- kv q4: 15 s, 15.7 GiB
- mtp 1: 16 s, 20.9 GiB
- context drafts: 17 s, 17.6 GiB
- fast: 15 s, 21.7 GiB
- fast, bridge: 19 s, 19.1 GiB
- mtp 4: 17 s, 23.9 GiB
- mtp 4, specfit: 15 s, 21.5 GiB

## Answers (tuned)

**Write a Python function that merges overlapping intervals, with two tests.**

~~~~
```python
from typing import Iterable, List, Sequence, Tuple

Interval = Tuple[float, float]


def merge_intervals(intervals: Iterable[Sequence[float]]) -> List[Interval]:
    """Merge overlapping (and touching) intervals.

    Args:
        intervals: An iterable of (start, end) pairs.

    Returns:
        A new sorted list of merged, non-overlapping intervals as tuples.

    Examples:
        >>> merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])
        [(1, 6), (8, 10), (15, 18)]
    """
    items = sorted(intervals)          # sort by start, then end
    if not items:
        return []

    merged: List[List[float]] = [list(items[0])]
    for start, end in items[1:]:
        last = merged[-1]
        if start <= last[1]:           # overlaps or touches the previous one
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])

    return [tuple(iv) for iv in merged]
```

Tests:

```python
import unittest


class TestMergeIntervals(unittest.TestCase):
    def test_merges_overlapping_and_unsorted(self):
        self.assertEqual(
            merge_intervals([(8, 10), (1, 3), (2, 6), (15, 18)]),
            [(1, 6), (8, 10), (15, 18)],
        )

    def test_disjoint_and_empty_input(self):
        self.assertEqual(
            merge_intervals([(5, 7), (1, 2), (10, 12)]),
            [(1, 2), (5, 7), (10, 12)],
        )
        self.assertEqual(merge_intervals([]), [])


if __name__ == "__main__":
    unittest.main()
```

Notes:
- Sorting first makes it O(n log n) overall, and handles unsorted input.
- `start <= last[1]` treats touching intervals like `(1, 2), (2, 3)` as merged into `(1, 3)`. Use `start < last[1]` if you want them kept separate.
- The input is never mutated; a new list of tuples is returned.
~~~~

**Erkläre in fünf Sätzen, warum der Himmel blau ist.**

~~~~
Der Sonnenlicht, das auf unsere Atmosphäre trifft, enthält alle Farben des sichtbaren Spektrums – von Rot mit langer Wellenlänge bis Violett mit kurzer Wellenlänge. Wenn dieses Licht auf die kleinen Moleküle von Stickstoff und Sauerstoff in der Luft trifft, wird es gestreut, und diese Streuung (Rayleigh-Streuung) wirkt umso stärker, je kürzer die Wellenlänge ist – etwa im Verhältnis 1/λ⁴. Blaues Licht wird daher rund zehnmal stärker gestreut als rotes und breitet sich in alle Richtungen über den gesamten Himmel aus. Unser Auge nimmt Blau zudem deutlich empfindlicher wahr als Violett, und ein Teil des ultravioletten und violetten Lichts wird von der Atmosphäre ohnehin absorbiert. Deshalb erscheint uns der Himmel am Tag blau, während die Sonne bei Sonnenauf- und -untergang durch eine viel dickere Luftschicht rot leuchtet, weil dabei vor allem das blaue Licht auf dem Weg verloren geht.
~~~~

**A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.**

~~~~
**12:15**

Adding 2 hours to 9:40 gives 11:40, then adding 35 minutes (20 to reach 12:00, plus 15 more) gives 12:15.
~~~~

**Repeat this function, renaming total to grand_total and adding type hints:

def total(items):
    result = 0
    for item in items:
        result += item.price * item.count
    return result
**

~~~~
```python
from typing import Iterable, Protocol


class PricedItem(Protocol):
    price: float
    count: int


def grand_total(items: Iterable[PricedItem]) -> float:
    result = 0.0
    for item in items:
        result += item.price * item.count
    return result
```

Notes:

- **`Protocol`** lets you type any object with `price` and `count` attributes without requiring a specific base class. If you already have a class (e.g. `Item`), you can drop the protocol and just write `items: Iterable[Item]`.
- I changed `result = 0` to `result = 0.0` so the accumulator matches the declared `float` return type. If your prices are integers, use `int` for both instead.
- On Python 3.9 and earlier, use `typing.Iterable`; on 3.9+, `collections.abc.Iterable` works too.

A more idiomatic version, if you want one:

```python
def grand_total(items: Iterable[PricedItem]) -> float:
    return sum(item.price * item.count for item in items)
```
~~~~

## Answers (plain)

**Write a Python function that merges overlapping intervals, with two tests.**

~~~~
```python
from typing import Iterable, List, Tuple

Number = float


def merge_intervals(intervals: Iterable[Tuple[Number, Number]]) -> List[Tuple[Number, Number]]:
    """Merge overlapping (or touching) intervals.

    Accepts any iterable of (start, end) pairs, in any order, and returns a
    sorted list of disjoint intervals covering the same points.

    >>> merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])
    [(1, 6), (8, 10), (15, 18)]
    """
    merged: List[Tuple[Number, Number]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            # Overlaps or touches the previous interval: extend it.
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
```

Tests:

```python
import unittest


class TestMergeIntervals(unittest.TestCase):
    def test_merges_overlapping_and_nested(self):
        self.assertEqual(
            merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]),
            [(1, 6), (8, 10), (15, 18)],
        )
        # Nested interval, unsorted input, and touching endpoints.
        self.assertEqual(
            merge_intervals([(10, 12), (1, 100), (50, 60), (200, 201)]),
            [(1, 100), (200, 201)],
        )

    def test_edge_cases(self):
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals([(5, 5)]), [(5, 5)])
        # Identical intervals collapse to one.
        self.assertEqual(merge_intervals([(0, 1), (0, 1)]), [(0, 1)])


if __name__ == "__main__":
    unittest.main()
```

Notes on the design:

- **Complexity:** O(n log n) for the sort, O(n) for the scan — optimal, since you must at least look at every interval.
- **Touching intervals** like `(1, 3)` and `(3, 4)` are merged into `(1, 4)`. If you'd rather keep them separate, change the condition to `start < merged[-1][1]`.
- The function assumes `start <= end` for each input; malformed intervals aren't validated.
~~~~

**Erkläre in fünf Sätzen, warum der Himmel blau ist.**

~~~~
**Warum der Himmel blau ist**

Sonnenlicht ist für unser Auge weiß, setzt sich aber aus Licht aller Farben (Wellenlängen) zusammen. Wenn dieses Licht auf die kleinen Moleküle der Luft trifft, wird es gestreut – dieser Vorgang heißt Rayleigh-Streuung. Die Streuung wirkt dabei umso stärker, je kürzer die Wellenlänge des Lichts ist, weshalb blaues Licht etwa zehnmal stärker gestreut wird als rotes. Dieses in alle Richtungen verstreute blaue Licht erreicht unsere Augen aus jedem Teil des Himmels, und so erscheint er uns blau. Dass er nicht violett leuchtet, liegt daran, dass die Sonne weniger Violett aussendet, die Luft einen Teil davon absorbiert und unser Auge für Blau deutlich empfindlicher ist.
~~~~

**A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.**

~~~~
**12:15** (noon)

Adding 2 hours to 9:40 gives 11:40, then adding 35 minutes crosses noon to reach 12:15.
~~~~

**Repeat this function, renaming total to grand_total and adding type hints:

def total(items):
    result = 0
    for item in items:
        result += item.price * item.count
    return result
**

~~~~
```python
def grand_total(items: Iterable[PricedItem]) -> float:
    result: float = 0
    for item in items:
        result += item.price * item.count
    return result
```

Since `items` is a sequence of objects with `price` and `count` attributes, you'll want a type for those. A `Protocol` is the cleanest option because it works with any object that has the right attributes, not just a specific class:

```python
from collections.abc import Iterable
from typing import Protocol


class PricedItem(Protocol):
    price: float
    count: int


def grand_total(items: Iterable[PricedItem]) -> float:
    result: float = 0
    for item in items:
        result += item.price * item.count
    return result
```

A couple of notes:

- I used `Iterable` rather than `list` so the function accepts any iterable (generators, tuples, sets, etc.). Use `Sequence[PricedItem]` if you specifically need indexing or `len()`.
- `result: float = 0` is fine — `int` is compatible with `float` in the type system, and the annotation tells readers what the function returns. If your prices are `Decimal` or `int` throughout, change the return type accordingly.
- If you're on Python 3.12+, you can write this more compactly with `def grand_total(items: Iterable[PricedItem]) -> float:` and PEP 695 generics, but the above is compatible back to 3.8.
~~~~

## Answers (kv q4)

**Write a Python function that merges overlapping intervals, with two tests.**

~~~~
## Implementation

```python
from typing import Iterable, List, Tuple

Interval = Tuple[float, float]


def merge_intervals(intervals: Iterable[Interval]) -> List[Interval]:
    """Merge overlapping intervals.

    Args:
        intervals: An iterable of (start, end) pairs. Order doesn't matter.

    Returns:
        A new sorted list of disjoint intervals covering the same points.

    Raises:
        ValueError: If an interval is malformed (not a 2-tuple, or start > end).

    Examples:
        >>> merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])
        [(1, 6), (8, 10), (15, 18)]
    """
    normalized = []
    for interval in intervals:
        try:
            start, end = interval
        except (TypeError, ValueError):
            raise ValueError(f"Expected a (start, end) pair, got {interval!r}")
        if start > end:
            raise ValueError(f"Invalid interval: start {start} > end {end}")
        normalized.append((start, end))

    if not normalized:
        return []

    normalized.sort()

    merged: List[Interval] = [normalized[0]]
    for start, end in normalized[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            # Overlapping or touching: extend the current interval.
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))

    return merged
```

**How it works:** sorting by start time means any interval that can overlap the running result must overlap the *last* one added. So a single pass suffices — O(n log n) time (dominated by the sort), O(n) space.

## Tests

```python
def test_merges_overlapping_and_adjacent():
    assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [
        (1, 6), (8, 10), (15, 18)
    ]
    # Touching intervals (3, 4) and (4, 5) collapse into one.
    assert merge_intervals([(3, 4), (4, 5)]) == [(3, 5)]
    # Unsorted input, plus a fully contained interval.
    assert merge_intervals([(10, 12), (1, 20), (5, 6)]) == [(1, 20)]
    # Empty input.
    assert merge_intervals([]) == []


def test_rejects_invalid_intervals():
    import pytest

    with pytest.raises(ValueError):
        merge_intervals([(5, 1)])          # start > end
    with pytest.raises(ValueError):
        merge_intervals([(1, 2, 3)])      # wrong arity
```

If you'd rather not depend on `pytest`, swap the second test for:

```python
def test_rejects_invalid_intervals():
    for bad in ([(5, 1)], [(1, 2, 3)]):
        try:
            merge_intervals(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad}")
```

**One design note:** this treats intervals as *closed*, so `(1, 3)` and `(3, 5)` merge. If you're working with half-open intervals `[start, end)` — common in scheduling code — change the overlap check to `start < last_end` so that touching-but-not-overlapping ranges stay separate.
~~~~

**Erkläre in fünf Sätzen, warum der Himmel blau ist.**

~~~~
**Warum der Himmel blau ist – in fünf Sätzen:**

1. Das Sonnenlicht ist weiß, setzt sich aber aus allen Farben des sichtbaren Spektrums zusammen, also auch aus kurzwelligen (blau, violett) und langwelligen (rot, gelb) Anteilen.
2. Trifft dieses Licht auf die Erdatmosphäre, stößt es zahllos mit den kleinen Stickstoff- und Sauerstoffmolekülen der Luft zusammen.
3. Diese Teilchen streuen das Licht wellenlängenabhängig – die sogenannte Rayleigh-Streuung ist umso stärker, je kürzer die Wellenlänge ist (proportional zu 1/λ⁴), weshalb Blau etwa zehnmal stärker gestreut wird als Rot.
4. Die kurzwelligen blauen Lichtanteile werden dadurch in alle Richtungen zerstreut und erreichen unsere Augen genau deshalb auch aus Regionen des Himmels, die nicht direkt von der Sonne beleuchtet werden.
5. Dass wir den Himmel nicht violett wahrnehmen, liegt daran, dass die Sonne weniger violettes Licht aussendet, die Luft einen Teil davon absorbiert und unser Auge für Violett deutlich weniger empfindlich ist.
~~~~

**A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.**

~~~~
**12:15** (noon)

Adding 2 hours to 9:40 gives 11:40, then adding 35 minutes crosses noon to reach 12:15.
~~~~

**Repeat this function, renaming total to grand_total and adding type hints:

def total(items):
    result = 0
    for item in items:
        result += item.price * item.count
    return result
**

~~~~
```python
def grand_total(items: list[Item]) -> float:
    result = 0.0
    for item in items:
        result += item.price * item.count
    return result
```

Since `Item` isn't defined anywhere, here's a self-contained version using a `Protocol` so any object with the right attributes works:

```python
from typing import Iterable, Protocol


class PricedItem(Protocol):
    price: float
    count: int


def grand_total(items: Iterable[PricedItem]) -> float:
    result = 0.0
    for item in items:
        result += item.price * item.count
    return result
```

A couple of notes:

- I used `Iterable` rather than `list` so generators and other iterables work too; swap in `Sequence`/`list` if you specifically want indexing.
- If your prices are money, `Decimal` is usually the better choice than `float` — then annotate as `price: Decimal` and `result = Decimal(0)`.
~~~~

## Answers (mtp 1)

**Write a Python function that merges overlapping intervals, with two tests.**

~~~~
```python
from typing import Iterable, List, Tuple


def merge_intervals(intervals: Iterable[Iterable[float]]) -> List[Tuple[float, float]]:
    """Merge overlapping (or touching) intervals.

    Args:
        intervals: An iterable of (start, end) pairs.

    Returns:
        A new sorted list of merged (start, end) tuples.

    >>> merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])
    [(1, 6), (8, 10), (15, 18)]
    """
    merged: List[Tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            # Overlaps or touches the previous interval: extend it.
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
```

Tests:

```python
import unittest


class TestMergeIntervals(unittest.TestCase):
    def test_merges_overlapping_and_keeps_disjoint(self):
        self.assertEqual(
            merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]),
            [(1, 6), (8, 10), (15, 18)],
        )

    def test_handles_unsorted_contained_and_empty_input(self):
        # (2, 3) is fully contained in (1, 10); (10, 12) merely touches (1, 10).
        self.assertEqual(
            merge_intervals([(1, 10), (2, 3), (10, 12)]),
            [(1, 12)],
        )
        self.assertEqual(merge_intervals([]), [])


if __name__ == "__main__":
    unittest.main()
```

Notes:

- Sorting first makes it O(n log n) and handles unsorted input; the scan is linear.
- Touching intervals like `(1, 10)` and `(10, 12)` are merged. If you want only *strict* overlaps merged, change `start <= merged[-1][1]` to `start < merged[-1][1]`.
- The input is never mutated, since a new list is built.
~~~~

**Erkläre in fünf Sätzen, warum der Himmel blau ist.**

~~~~
Der Sonnenlicht, das die Erde erreicht, enthält alle Farben des sichtbaren Spektrums – von Rot bis Violett. Trifft es auf die Moleküle der Atmosphäre (hauptsächlich Stickstoff und Sauerstoff), wird es gestreut; dieser Vorgang heißt Rayleigh-Streuung. Die Streuung wirkt dabei wellenlängenabhängig: Kurze Wellen wie Blau und Violett werden viel stärker abgelenkt als lange Wellen wie Rot und Gelb. Deshalb verteilen sich die blauen Anteile des Lichts im gesamten Himmel und erreichen unsere Augen aus jeder Richtung, während das rote Licht weitgehend geradlinig durchscheint. Dass wir den Himmel blau und nicht violett wahrnehmen, liegt daran, dass die Sonne weniger violett emittiert, unsere Augen für Blau empfindlicher sind und ein Teil des Violetts in der oberen Atmosphäre absorbiert wird.
~~~~

**A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.**

~~~~
**12:15** (noon)

Adding 2 hours to 9:40 gives 11:40, then adding 35 minutes crosses noon to reach 12:15.
~~~~

**Repeat this function, renaming total to grand_total and adding type hints:

def total(items):
    result = 0
    for item in items:
        result += item.price * item.count
    return result
**

~~~~
```python
from collections.abc import Iterable


def grand_total(items: Iterable[float]) -> float:
    result = 0
    for item in items:
        result += item.price * item.count
    return result
```

That annotation is a bit of a lie, though — `items` isn't floats, it's objects with `.price` and `.count`. A `Protocol` describes it accurately:

```python
from collections.abc import Iterable
from typing import Protocol


class PricedItem(Protocol):
    price: float
    count: int


def grand_total(items: Iterable[PricedItem]) -> float:
    result = 0
    for item in items:
        result += item.price * item.count
    return result
```

A couple of notes:

- I left `result = 0` as-is rather than `0.0` to keep the behavior identical; the return type is `float` either way, since `int` is accepted where `float` is expected under PEP 484.
- If you're on Python 3.11 or earlier and want to avoid `Protocol`, a `dataclass` with `price: float` and `count: int` works as the annotation target too.
- If `count` can be negative (refunds, returns), the signature is fine as written; if not, `Annotated[int, Ge(0)]` from `typing_extensions` documents the constraint.
~~~~

## Answers (context drafts)

**Write a Python function that merges overlapping intervals, with two tests.**

~~~~
## Implementation

```python
from typing import Iterable, List, Sequence, Tuple

Interval = Tuple[float, float]


def merge_intervals(intervals: Iterable[Sequence[float]]) -> List[Interval]:
    """Merge overlapping (or touching) intervals.

    Args:
        intervals: An iterable of (start, end) pairs. Order doesn't matter.

    Returns:
        A new list of disjoint intervals, sorted by start time.

    Examples:
        >>> merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])
        [(1, 6), (8, 10), (15, 18)]
    """
    sorted_intervals = sorted(intervals)  # sort by start, then end
    merged: List[Interval] = []

    for start, end in sorted_intervals:
        if merged and start <= merged[-1][1]:
            # Overlaps or touches the previous interval -> extend it.
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    return merged
```

**How it works:** sorting by start time guarantees that any interval which can overlap the current one must overlap the *last* one added to the result. So a single pass with `O(n log n)` time and `O(n)` space suffices — no need to compare every pair.

Note that intervals which merely *touch* (e.g. `(1, 2)` and `(2, 3)`) are merged, since `start <= prev_end`. If you want them kept separate, change the condition to `start < merged[-1][1]`.

## Tests

```python
def test_merges_overlapping_and_nested_intervals():
    # (2, 6) overlaps (1, 3); (10, 11) is nested inside (8, 12)
    assert merge_intervals([(1, 3), (2, 6), (8, 10), (10, 12), (15, 18)]) == [
        (1, 6),
        (8, 12),
        (15, 18),
    ]


def test_handles_unsorted_disjoint_and_empty_input():
    # Input order is irrelevant; disjoint intervals pass through untouched.
    assert merge_intervals([(15, 18), (1, 3), (8, 10)]) == [(1, 3), (8, 10), (15, 18)]
    # Touching intervals merge into one.
    assert merge_intervals([(1, 2), (2, 3)]) == [(1, 3)]
    # Empty input yields an empty list.
    assert merge_intervals([]) == []
```

Run them with `pytest`, or directly:

```python
if __name__ == "__main__":
    test_merges_overlapping_and_nested_intervals()
    test_handles_unsorted_disjoint_and_empty_input()
    print("All tests passed.")
```
~~~~

**Erkläre in fünf Sätzen, warum der Himmel blau ist.**

~~~~
**Warum der Himmel blau ist**

1. Das Sonnenlicht enthält alle Farben des sichtbaren Spektrums, die sich von Violett über Blau und Grün bis Rot zusammenfügen.
2. Wenn dieses Licht auf die Moleküle der Erdatmosphäre trifft, wird es gestreut – ein Vorgang, den man als Rayleigh-Streuung bezeichnet.
3. Die Streuung wirkt dabei Wellenlängeabhängig: kurzwelliges Licht, also Blau und Violett, wird etwa zehnmal stärker abgelenkt als langwelliges Rot.
4. Dadurch verteilt sich das blaue Licht im gesamten Himmel und erreicht unsere Augen aus jeder Richtung – der Himmel erscheint uns blau, während die direkt scheinende Sonne eher gelblich wirkt.
5. Dass wir Blau und nicht Violett sehen, liegt daran, dass unser Auge für Violett weniger empfindlich ist und ein Teil davon bereits in höheren Schichten absorbiert wird.
~~~~

**A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.**

~~~~
**12:15** (noon)

Adding 2 hours to 9:40 gives 11:40, then adding 35 minutes crosses noon to reach 12:15.
~~~~

**Repeat this function, renaming total to grand_total and adding type hints:

def total(items):
    result = 0
    for item in items:
        result += item.price * item.count
    return result
**

~~~~
```python
def grand_total(items: list[Item]) -> float:
    result: float = 0
    for item in items:
        result += item.price * item.count
    return result
```

A couple of notes on the choices:

- **`Iterable` vs `list`**: if the function only reads the items once, `Iterable[Item]` (or `Sequence[Item]`) is more flexible than `list[Item]` — it also accepts tuples, generators, sets, etc.
- **`float` vs `int`**: I assumed `price` is a float. If prices are integers, use `int` for both the parameter's `price` attribute and the return type.
- **`result: float = 0`**: the annotation is optional here since Python infers `int` from `0`, but it makes the intent explicit and avoids a mypy complaint if `price` is a float.

If you don't have an `Item` class defined yet, you can describe the shape with a `Protocol` so the function works with any object having those attributes:

```python
from collections.abc import Iterable
from typing import Protocol


class PricedItem(Protocol):
    price: float
    count: int


def grand_total(items: Iterable[PricedItem]) -> float:
    result: float = 0
    for item in items:
        result += item.price * item.count
    return result
```
~~~~

## Answers (fast)

**Write a Python function that merges overlapping intervals, with two tests.**

~~~~
```python
from typing import Iterable, List, Tuple

Interval = Tuple[float, float]


def merge_intervals(intervals: Iterable[Interval]) -> List[Interval]:
    """Merge overlapping intervals.

    Each interval is a (start, end) pair with inclusive endpoints.
    Intervals that merely touch, e.g. (1, 2) and (2, 3), are merged too.

    Returns a new sorted list of disjoint intervals.
    Time complexity: O(n log n).
    """
    merged: List[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            # Overlaps the previous interval: extend its end if needed.
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
```

```python
import unittest


class TestMergeIntervals(unittest.TestCase):
    def test_merges_overlapping_and_touching(self):
        self.assertEqual(
            merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18), (17, 20)]),
            [(1, 6), (8, 10), (15, 20)],
        )
        # Touching intervals collapse; input need not be sorted.
        self.assertEqual(
            merge_intervals([(2, 3), (4, 5), (6, 7), (8, 10), (12, 15), (16, 18)]),
            [(2, 3), (4, 5), (6, 7), (8, 10), (12, 15), (16, 18)],
        )
        self.assertEqual(merge_intervals([(1, 2), (2, 3)]), [(1, 2, 3)][:1] + [(2, 3)])

    def test_edge_cases(self):
        self.assertEqual(merge_intervals([]), [])
        self.assertEqual(merge_intervals([(5, 7)]), [(5, 7)])
        # A contained interval disappears into its container.
        self.assertEqual(merge_intervals([(1, 10), (2, 3)]), [(1, 10)])
        # Zero-length intervals are handled.
        self.assertEqual(merge_intervals([(1, 1), (1, 1)]), [(1, 1)])


if __name__ == "__main__":
    unittest.main()
```

Two notes on the tests above: the third assertion in `test_merges_overlapping_and_touching` is convoluted — replace it with the direct check `self.assertEqual(merge_intervals([(1, 2), (2, 3)]), [(1, 3)])`. The rest is fine as written.

How it works: sorting by start time guarantees that any interval overlapping an earlier one overlaps the *last* one added to `merged`, so a single pass suffices. The `max` on the end handles intervals fully contained in a previous one.
~~~~

**Erkläre in fünf Sätzen, warum der Himmel blau ist.**

~~~~
**Warum der Himmel blau ist**

Sonnenlicht ist weiß und enthält alle Farben des sichtbaren Spektrums – von Rot (lange Wellenlänge) bis Violett (kurze Wellenlänge). Wenn dieses Licht auf die Erdatmosphäre trifft, stößt es mit den sehr kleinen Molekülen von Stickstoff und Sauerstoff zusammen und wird dabei gestreut. Diese sogenannte Rayleigh-Streuung wirkt besonders stark bei kurzwelligem Licht, denn die Streuintensität nimmt mit der vierten Potenz der Wellenlänge ab. Deshalb wird blaues Licht viel stärker in alle Richtungen zerstreut als rotes oder gelbes, und dieses gestreute Licht erreicht unsere Augen aus allen Himmelsrichtungen. Der Himmel erscheint uns daher blau – nicht violett, weil die Sonne weniger Violett emittiert und unser Auge für Blau deutlich empfindlicher ist.
~~~~

**A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.**

~~~~
**12:15**

Adding 2 hours to 9:40 gives 11:40, then adding 35 minutes (20 to reach 12:00, plus 15 more) gives 12:15.
~~~~

**Repeat this function, renaming total to grand_total and adding type hints:

def total(items):
    result = 0
    for item in items:
        result += item.price * item.count
    return result
**

~~~~
```python
from typing import Iterable, Protocol


class PricedItem(Protocol):
    price: float
    count: int


def grand_total(items: Iterable[PricedItem]) -> float:
    result: float = 0.0
    for item in items:
        result += item.price * item.count
    return result
```

A lighter version if you don't want the `Protocol`:

```python
from typing import Any, Iterable


def grand_total(items: Iterable[Any]) -> float:
    result: float = 0.0
    for item in items:
        result += item.price * item.count
    return result
```

Two notes:
- I typed the return as `float` and initialized `result` to `0.0`, since prices are usually fractional. If your prices are always integers, use `int` and `result = 0` instead.
- `Iterable` rather than `Sequence`/`List` so it works with any iterable of items.
~~~~

## Answers (fast, bridge)

**Write a Python function that merges overlapping intervals, with two tests.**

~~~~
## Implementation

```python
from typing import List, Tuple

Interval = Tuple[int, int]


def merge_intervals(intervals: List[Interval]) -> List[Interval]:
    """Merge overlapping intervals.

    Intervals are inclusive half-open pairs [start, end). Touching intervals
    like (1, 3) and (3, 5) are merged since they share a boundary.

    Args:
        intervals: Unsorted list of (start, end) pairs.

    Returns:
        A new sorted list of non-overlapping intervals.

    Raises:
        ValueError: If any interval has start > end.
    """
    if not intervals:
        return []

    for start, end in intervals:
        if start > end:
            raise ValueError(f"Invalid interval: ({start}, {end})")

    # Sort by start, breaking ties by end so nested intervals collapse correctly.
    intervals = sorted(intervals)

    merged: List[Interval] = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            # Overlapping or touching: extend the current interval.
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))

    return merged
```

## Tests

```python
def test_merge_overlapping():
    """Overlapping and touching intervals collapse into one."""
    assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]
    assert merge_intervals([(1, 4), (4, 5)]) == [(1, 5)]          # touching
    assert merge_intervals([(1, 10), (2, 3)]) == [(1, 10)]        # nested
    assert merge_intervals([]) == []                              # empty


def test_merge_unsorted_and_disjoint():
    """Input order doesn't matter; disjoint intervals pass through unchanged."""
    assert merge_intervals([(8, 10), (1, 3), (2, 6)]) == [(1, 6), (8, 10)]
    assert merge_intervals([(5, 6), (1, 2)]) == [(1, 2), (5, 6)]
    assert merge_intervals([(0, 1)] * 5) == [(0, 1)]              # duplicates


if __name__ == "__main__":
    test_merge_overlapping()
    test_merge_unsorted_and_disjoint()
    print("All tests passed.")
```

## Notes

- **Complexity:** O(n log n) time from the sort, O(n) space for the output.
- **Boundary convention:** I used half-open `[start, end)`, so `(1, 3)` and `(3, 5)` merge. If your intervals are *closed* (e.g. meeting times where a gap of zero still counts as separate), change the condition to `start <= last_end` → `start < last_end`... actually for closed intervals you'd typically want `start <= last_end + 1` to also bridge integer gaps. Let me know which convention your data uses and I can adjust.
- **Floats:** works fine, but if you're merging float intervals, consider `math.isclose` for the boundary comparison to avoid precision issues.
~~~~

**Erkläre in fünf Sätzen, warum der Himmel blau ist.**

~~~~
**Warum der Himmel blau ist**

Sonnenlicht ist weiß, setzt sich aber aus allen Farben des sichtbaren Spektrums mit unterschiedlichen Wellenlängen zusammen. Trifft dieses Licht auf die Erdatmosphäre, wird es an den sehr kleinen Molekülen der Luft (vor allem Stickstoff und Sauerstoff) gestreut – ein Vorgang, den man Rayleigh-Streuung nennt. Diese Streuung wirkt stark wellenlängenabhängig: Kurzwelliges Licht wird etwa nach dem vierten Kehrwert der Wellenlänge viel stärker zerstreut als langwelliges. Blaues Licht hat eine kurze Wellenlänge und wird daher in alle Richtungen in die Luft geschleudert, sodass es von überall am Himmel zu unseren Augen gelangt, während rotes Licht weitgehend gerade durchkommt. Dass wir Blau und nicht Violett sehen, liegt daran, dass die Sonne weniger violettes Licht aussendet, unsere Augen für Violett weniger empfindlich sind und ein Teil davon bereits in der Höhe gestreut wird.
~~~~

**A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.**

~~~~
**12:15** (noon)

Adding 2 hours to 9:40 gives 11:40, then adding 35 minutes (20 to reach 12:00, plus 15 more) gives 12:15.
~~~~

**Repeat this function, renaming total to grand_total and adding type hints:

def total(items):
    result = 0
    for item in items:
        result += item.price * item.count
    return result
**

~~~~
```python
from typing import Iterable


def grand_total(items: Iterable[object]) -> float:
    result = 0
    for item in items:
        result += item.price * item.count
    return result
```

A couple of notes:

**`Iterable[object]` is a placeholder.** Since `item` needs `.price` and `.count`, a `Protocol` describes the requirement more accurately and lets type checkers verify callers:

```python
from typing import Iterable, Protocol


class Priced(Protocol):
    price: float
    count: int


def grand_total(items: Iterable[Priced]) -> float:
    result = 0
    for item in items:
        result += item.price * item.count
    return result
```

**Return type:** I used `float` because `result` starts as `0` (an `int`) but `item.price` is likely a float. If prices are integers (e.g. cents), use `int` instead. If you want to accept both, `float | int` works, though `float` alone is fine since `int` is compatible with `float` in most type checkers.
~~~~

## Answers (mtp 4)

**Write a Python function that merges overlapping intervals, with two tests.**

~~~~
```python
from typing import Iterable, List, Tuple


def merge_intervals(intervals: Iterable[Iterable[float]]) -> List[Tuple[float, float]]:
    """Merge overlapping intervals.

    Args:
        intervals: Iterable of (start, end) pairs; input order doesn't matter.

    Returns:
        A new sorted list of disjoint intervals covering the same points.
        Intervals that merely touch (e.g. (1, 2) and (2, 3)) are merged.

    Examples:
        >>> merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])
        [(1, 6), (8, 10), (15, 18)]
    """
    spans = sorted((start, end) for start, end in intervals)
    if not spans:
        return []

    merged: List[List[float]] = [list(spans[0])]
    for start, end in spans[1:]:
        if start <= merged[-1][1]:          # overlaps or touches the last one
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return [tuple(iv) for iv in merged]
```

Tests:

```python
import unittest


class TestMergeIntervals(unittest.TestCase):
    def test_merges_overlapping_and_keeps_disjoint(self):
        self.assertEqual(
            merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]),
            [(1, 6), (8, 10), (15, 18)],
        )

    def test_edge_cases(self):
        # Unsorted input, fully contained interval, touching intervals, empty input
        self.assertEqual(
            merge_intervals([(10, 12), (1, 3), (2, 20), (5, 6), (20, 21)]),
            [(1, 21)],
        )
        self.assertEqual(merge_intervals([]), [])


if __name__ == "__main__":
    unittest.main()
```

**How it works:** sort by start time, then sweep once, extending the current interval whenever the next one starts at or before its end. Runs in O(n log n) time (dominated by the sort) and O(n) space.

If you'd rather keep touching intervals separate, change the condition to `start < merged[-1][1]`.
~~~~

**Erkläre in fünf Sätzen, warum der Himmel blau ist.**

~~~~
**Warum der Himmel blau ist – in fünf Sätzen**

1. Das Sonnenlicht ist eigentlich weiß, setzt sich aber aus allen Farben des sichtbaren Spektrums mit unterschiedlichen Wellenlängen zusammen.
2. Trifft es auf die Erdatmosphäre, stößt es zahllose Male mit den sehr kleinen Molekülen aus Stickstoff und Sauerstoff zusammen – eine sogenannte Rayleigh-Streuung.
3. Diese Streuung wirkt wellenlängenabhängig: Je kürzer die Wellenlänge, desto stärker wird das Licht gestreut (die Streuintensität nimmt mit der vierten Potenz der Wellenlänge zu).
4. Blaues Licht hat mit etwa 450 Nanometern eine kurze Wellenlänge und wird daher besonders stark in alle Richtungen zerstreut, sodass es aus jedem Teil des Himmels gleichzeitig auf unser Auge trifft.
5. Dass wir den Himmel blau und nicht violett wahrnehmen, liegt daran, dass die Sonne weniger violettes Licht aussendet, unsere Augen für Violett deutlich weniger empfindlich sind und ein Teil des UV-Lichts von der Atmosphäre absorbiert wird.
~~~~

**A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.**

~~~~
**12:15** (12:15 PM)

Adding 2 hours to 9:40 gives 11:40, then adding 35 minutes crosses noon to reach 12:15.
~~~~

**Repeat this function, renaming total to grand_total and adding type hints:

def total(items):
    result = 0
    for item in items:
        result += item.price * item.count
    return result
**

~~~~
```python
from typing import Iterable, Protocol


class PricedItem(Protocol):
    price: float
    count: int


def grand_total(items: Iterable[PricedItem]) -> float:
    result: float = 0.0
    for item in items:
        result += item.price * item.count
    return result
```

A couple of notes:

- **`Protocol`** lets you pass any object with `price` and `count` attributes (duck typing) without requiring a shared base class. If your items already share a class, you can drop the protocol and just annotate `items: Iterable[Item]`.
- **`float` vs `int`**: I used `float` assuming prices can be fractional. If prices are integers, use `int` throughout. For real money, `decimal.Decimal` is usually the safer choice:

```python
from decimal import Decimal
from typing import Iterable, Protocol


class PricedItem(Protocol):
    price: Decimal
    count: int


def grand_total(items: Iterable[PricedItem]) -> Decimal:
    result: Decimal = Decimal(0)
    for item in items:
        result += item.price * item.count
    return result
```

If you're on Python 3.12+, you can use the modern syntax:

```python
def grand_total(items: Iterable[PricedItem]) -> float:
    ...
```

with `Protocol` imported from `typing` (or `collections.abc` for `Iterable`).
~~~~

## Answers (mtp 4, specfit)

**Write a Python function that merges overlapping intervals, with two tests.**

~~~~
```python
from typing import Iterable, List, Tuple


def merge_intervals(intervals: Iterable[Iterable[float]]) -> List[Tuple[float, float]]:
    """Merge overlapping (or touching) intervals.

    Each interval is a (start, end) pair. Intervals that overlap or share an
    endpoint, e.g. (1, 3) and (3, 5), are combined into (1, 5).

    Returns a new list of disjoint intervals sorted by start.
    """
    merged: List[Tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            # Overlaps the previous interval: extend its end if needed.
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def test_merges_overlapping_and_disjoint():
    assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [
        (1, 6), (8, 10), (15, 18)
    ]


def test_handles_empty_touching_and_nested():
    assert merge_intervals([]) == []
    assert merge_intervals([(1, 10), (2, 3)]) == [(1, 10)]      # nested
    assert merge_intervals([(3, 5), (5, 7)]) == [(3, 7)]        # touching
    assert merge_intervals([(5, 6), (1, 2)]) == [(1, 2), (5, 6)]  # unsorted input
```

**How it works:** sorting by start means any interval that can overlap the running result must overlap the *last* one appended, so a single pass suffices — O(n log n) time, O(n) space. The `max` on the end handles intervals fully contained in an earlier one.

Run with `pytest`, or just call the test functions directly.
~~~~

**Erkläre in fünf Sätzen, warum der Himmel blau ist.**

~~~~
**Warum der Himmel blau ist**

Sonnenlicht ist eigentlich weiß, setzt sich aber aus allen Farben des sichtbaren Spektrums zusammen – von Rot (lange Wellenlänge) bis Violett (kurze Wellenlänge). Trifft dieses Licht auf die Moleküle der Erdatmosphäre (hauptsächlich Stickstoff und Sauerstoff), wird es gestreut; dieser Vorgang heißt Rayleigh-Streuung. Die Streuung wirkt dabei much stärker bei kurzen Wellenlängen (proportional zu 1/λ⁴), sodass blaues Licht etwa zehnmal stärker gestreut wird als rotes. Dadurch wird das blaue Licht in alle Richtungen zerstreut und erreicht unsere Augen aus jedem Teil des Himmels – der Himmel erscheint blau, während direkt von der Sonne kommendes Licht eher gelblich-weiß wirkt. Dass wir Blau und nicht Violett sehen, liegt daran, dass die Sonne weniger Violett emittiert, die obere Atmosphäre etwas davon absorbiert und unser Auge für Violett viel weniger empfindlich ist.
~~~~

**A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.**

~~~~
**12:15**

Adding 2 hours to 9:40 gives 11:40, then adding 35 minutes (20 to reach 12:00, plus 15 more) gives 12:15.
~~~~

**Repeat this function, renaming total to grand_total and adding type hints:

def total(items):
    result = 0
    for item in items:
        result += item.price * item.count
    return result
**

~~~~
```python
from typing import Iterable, Protocol


class PricedItem(Protocol):
    price: float
    count: int


def grand_total(items: Iterable[PricedItem]) -> float:
    result: float = 0.0
    for item in items:
        result += item.price * item.count
    return result
```

Notes:

- **`Protocol`** lets the function accept any object with `price` and `count` attributes (e.g. a `dataclass`, `NamedTuple`, or ORM model) without requiring inheritance. On Python 3.8+, use `typing_extensions.Protocol` or `typing.Protocol` (3.8+ has it in `typing`).
- **`Iterable`** rather than `list`/`Sequence`, since the body only iterates once — this also allows generators.
- **`float`** return type is safe: `int` is accepted wherever `float` is expected, so integer prices still type-check. If you want to preserve exact integer arithmetic, use `numbers.Number` or a `TypeVar` instead.

If you'd rather keep it minimal and don't care about structural checking:

```python
from typing import Any, Iterable


def grand_total(items: Iterable[Any]) -> float:
    result: float = 0.0
    for item in items:
        result += item.price * item.count
    return result
```
~~~~

## Commands and memory plans

### tuned

`/home/gredo11/src/bun-engine/bin/bun-engine rusting run --main 0 --chunk dynamic --set STRATA_CHUNK_MAX=1024 --ctx 16384`

~~~~
card    : 0 (NVIDIA GeForce RTX 2060)
env     : STRATA_SAVED_HOST=1 STRATA_IQ3_FAST=1 STRATA_ROW_PF=1568 STRATA_CHUNK_MAX=1024
[20:32:57] settings: ctx 16384, kv f16, chunk 256 (flag), mtp 0 (default), short 32 (default), threads 8 (default), cache-ram 2048 MB
[20:32:57] expert slots for the prefill buffer: 44 out (the slab is covered) at 6.5 GB/s, 0 back (the pool strip is full) at 0.0 GB/s; 61 of 198 MB of host copies in use; pools end 0 MB below the slab
[20:32:57] prefill buffer: 512 tokens, 132 MB at 0x3f2d58860; expert slots 961; VRAM 1565 MB free (12 ms)
[20:33:03] expert slots for the prefill buffer: 0 out (the slab is covered) at 0.0 GB/s, 44 back (the pool strip is full) at 6.5 GB/s; 0 of 198 MB of host copies in use; pools end 5 MB below the slab
[20:33:03] prefill buffer: 256 tokens, 66 MB at 0x3f6f99860; expert slots 1005; VRAM 1565 MB free (12 ms)
[20:34:50] expert slots for the prefill buffer: 140 out (the slab is covered) at 5.8 GB/s, 0 back (the pool strip is full) at 0.0 GB/s; 194 of 198 MB of host copies in use; pools end 1 MB below the slab
[20:34:50] prefill buffer: 1024 tokens, 265 MB at 0x3ea8d6860; expert slots 865; VRAM 1478 MB free (418 ms)
[20:35:05] expert slots for the prefill buffer: 0 out (the slab is covered) at 0.0 GB/s, 140 back (the pool strip is full) at 6.5 GB/s; 0 of 198 MB of host copies in use; pools end 5 MB below the slab
[20:35:05] prefill buffer: 256 tokens, 66 MB at 0x3f6f99860; expert slots 1005; VRAM 1478 MB free (36 ms)
~~~~

### plain

`/home/gredo11/src/bun-engine/bin/bun-engine rusting run --ctx 16384 --mtp 0`

~~~~
card    : 0 (NVIDIA GeForce RTX 2060)
env     : STRATA_SAVED_HOST=1 STRATA_IQ3_FAST=1 STRATA_ROW_PF=1568
[20:36:20] settings: ctx 16384, kv f16, chunk 4096 (default), mtp 0 (flag), short 32 (default), threads 8 (default), cache-ram 2048 MB
~~~~

### kv q4

`/home/gredo11/src/bun-engine/bin/bun-engine rusting run --ctx 16384 --mtp 0 -- --kv q4`

~~~~
card    : 0 (NVIDIA GeForce RTX 2060)
env     : STRATA_SAVED_HOST=1 STRATA_IQ3_FAST=1 STRATA_ROW_PF=1568
[20:39:32] settings: ctx 16384, kv q4, chunk 4096 (default), mtp 0 (flag), short 32 (default), threads 8 (default), cache-ram 2048 MB
~~~~

### mtp 1

`/home/gredo11/src/bun-engine/bin/bun-engine rusting run --ctx 16384 --mtp 1`

~~~~
card    : 0 (NVIDIA GeForce RTX 2060)
env     : STRATA_SAVED_HOST=1 STRATA_IQ3_FAST=1 STRATA_ROW_PF=1568
[20:43:03] settings: ctx 16384, kv f16, chunk 4096 (default), mtp 1 (flag), short 32 (default), threads 8 (default), cache-ram 2048 MB
~~~~

### context drafts

`/home/gredo11/src/bun-engine/bin/bun-engine rusting run --ctx 16384 --mtp 0 -- --spec-type ngram-mod`

~~~~
card    : 0 (NVIDIA GeForce RTX 2060)
env     : STRATA_SAVED_HOST=1 STRATA_IQ3_FAST=1 STRATA_ROW_PF=1568
[20:46:13] settings: ctx 16384, kv f16, chunk 4096 (default), mtp 0 (flag), short 32 (default), threads 8 (default), cache-ram 2048 MB
~~~~

### fast

`/home/gredo11/src/bun-engine/bin/bun-engine rusting run --ctx 16384 --fast`

~~~~
card    : 0 (NVIDIA GeForce RTX 2060)
env     : STRATA_SNAP_DRAFTS=8 STRATA_SAVED_HOST=1 STRATA_IQ3_FAST=1 STRATA_ROW_PF=1568
[20:50:00] settings: ctx 16384, kv q4, chunk 4096 (default), mtp 1 (flag), short 32 (default), threads 8 (default), cache-ram 2048 MB
~~~~

### fast, bridge

`/home/gredo11/src/bun-engine/bin/bun-engine rusting run --ctx 16384 --fast --bridge`

~~~~
card    : 0 (NVIDIA GeForce RTX 2060)
env     : STRATA_DRAFTBRIDGE=1 STRATA_SNAP_DRAFTS=8 STRATA_SAVED_HOST=1 STRATA_IQ3_FAST=1 STRATA_ROW_PF=1568
[20:53:13] settings: ctx 16384, kv q4, chunk 4096 (default), mtp 1 (flag), short 32 (default), threads 8 (default), cache-ram 2048 MB
~~~~

### mtp 4

`/home/gredo11/src/bun-engine/bin/bun-engine rusting run --ctx 16384 --mtp 4`

~~~~
card    : 0 (NVIDIA GeForce RTX 2060)
env     : STRATA_SAVED_HOST=1 STRATA_IQ3_FAST=1 STRATA_ROW_PF=1568
[20:56:25] settings: ctx 16384, kv f16, chunk 4096 (default), mtp 4 (flag), short 32 (default), threads 8 (default), cache-ram 2048 MB
~~~~

### mtp 4, specfit

`/home/gredo11/src/bun-engine/bin/bun-engine rusting run --ctx 16384 --mtp 4 --specfit`

~~~~
card    : 0 (NVIDIA GeForce RTX 2060)
env     : STRATA_SPECFIT=1 STRATA_SAVED_HOST=1 STRATA_IQ3_FAST=1 STRATA_ROW_PF=1568
[20:59:50] settings: ctx 16384, kv f16, chunk 4096 (default), mtp 4 (flag), short 32 (default), threads 8 (default), cache-ram 2048 MB
~~~~
