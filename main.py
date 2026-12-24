"""Minimum set cover by branch-and-bound over element bitmasks.

Each instance (universe of at most 40 elements, at most 64 subsets) is
solved exactly:

1.  Subsets are int bitmasks.  Empty, repeated and contained subsets are
    discarded; a smallest cover never needs them.
2.  A greedy cover, improved by seeded restarts and by deleting subsets
    whose elements are covered by the rest, gives an upper bound.
3.  Three lower bounds are combined: the largest-subset size bound, a
    packing of elements pairwise sharing no subset, and a fractional
    packing obtained by primal-dual water-filling (all element weights
    rise together until a subset saturates; saturated subsets retire
    their elements).  The resulting weights are dual feasible, so the
    weight of any uncovered remainder also bounds the subsets still
    needed inside the search, read off through per-byte sum tables.
4.  The remaining gap is closed by a decision search for
    k = lower bound, lower bound + 1, ... subsets.  A node is pruned
    when the k largest subset gains cannot reach the uncovered count,
    when the dual weight of the remainder exceeds k, when a packing of
    the remainder exceeds k, or when the same remainder was already
    proved uncoverable with at least k subsets.  Branching picks the
    uncovered element lying in the fewest subsets and tries those
    subsets in decreasing gain order, skipping any candidate whose
    newly covered elements are contained in an earlier candidate's.

Standard library only; reads /input/<id>.in, writes /output/<id>.out.
"""

import os
import random
import sys
from math import ceil


class Instance:
    """Precomputed tables for one set-cover instance."""

    def __init__(self, universe, raw_masks):
        self.universe = universe
        self.full = (1 << universe) - 1
        union = 0
        for mask in raw_masks:
            union |= mask
        self.possible = union == self.full

        ranked = sorted({m for m in raw_masks if m}, key=int.bit_count, reverse=True)
        maximal = []
        for mask in ranked:
            if not any(mask | kept == kept for kept in maximal):
                maximal.append(mask)
        self.subsets = maximal

        self.cover = [[] for _ in range(universe)]
        self.conflict = [0] * universe
        for mask in maximal:
            rest = mask
            while rest:
                bit = rest & -rest
                element = bit.bit_length() - 1
                self.cover[element].append(mask)
                self.conflict[element] |= mask
                rest ^= bit
        for lst in self.cover:
            lst.sort(key=int.bit_count, reverse=True)

    def greedy_cover(self, rng):
        uncovered = self.full
        chosen = []
        while uncovered:
            best_gain = -1
            best = []
            for mask in self.subsets:
                gain = (mask & uncovered).bit_count()
                if gain > best_gain:
                    best_gain, best = gain, [mask]
                elif gain == best_gain:
                    best.append(mask)
            pick = rng.choice(best) if rng is not None and len(best) > 1 else best[0]
            chosen.append(pick)
            uncovered &= ~pick
        # Delete subsets made redundant by the others.
        index = 0
        while index < len(chosen):
            rest = 0
            for j, mask in enumerate(chosen):
                if j != index:
                    rest |= mask
            if rest == self.full:
                chosen.pop(index)
            else:
                index += 1
        return len(chosen)

    def packing_bound(self, uncovered):
        count = 0
        rest = uncovered
        while rest:
            bit = rest & -rest
            count += 1
            rest &= ~self.conflict[bit.bit_length() - 1]
        return count

    def dual_weights(self):
        """Water-filling fractional packing weights and their total."""
        active = self.full
        residual = [1.0] * len(self.subsets)
        rounds = []
        while active:
            delta = float("inf")
            tight = 0
            counts = []
            for i, mask in enumerate(self.subsets):
                count = (mask & active).bit_count()
                counts.append(count)
                if count and residual[i] / count < delta:
                    delta = residual[i] / count
                    tight = mask
            rounds.append((delta, active))
            for i, count in enumerate(counts):
                if count:
                    residual[i] -= delta * count
            active &= ~tight
        weights = [0.0] * self.universe
        for delta, mask in rounds:
            rest = mask
            while rest:
                bit = rest & -rest
                weights[bit.bit_length() - 1] += delta
                rest ^= bit
        return weights

    def solve(self):
        if not self.possible:
            return -1
        subsets = self.subsets
        sizes = sorted((m.bit_count() for m in subsets), reverse=True)
        prefix = [0]
        for size in sizes:
            prefix.append(prefix[-1] + size)
        lower = 1
        while prefix[lower] < self.universe:
            lower += 1
        lower = max(lower, self.packing_bound(self.full))

        upper = self.greedy_cover(None)
        weights = None
        if lower < upper:
            weights = self.dual_weights()
            lower = max(lower, ceil(sum(weights) - 1e-9))
        if lower < upper:
            rng = random.Random(20261225)
            for _ in range(12):
                upper = min(upper, self.greedy_cover(rng))
                if upper <= lower:
                    break
        if lower >= upper:
            return upper

        # Byte tables summing dual weights over any uncovered mask.
        tables = []
        for chunk in range((self.universe + 7) // 8):
            table = [0.0] * 256
            for value in range(1, 256):
                bit = value & -value
                element = chunk * 8 + bit.bit_length() - 1
                table[value] = table[value ^ bit] + (
                    weights[element] if element < self.universe else 0.0
                )
            tables.append(table)

        # Nibble tables packing every subset gain into one byte each of
        # a big integer, summed over 4-bit chunks of the remainder.
        markers = [0] * self.universe
        for index, mask in enumerate(subsets):
            marker = 1 << (8 * index)
            rest = mask
            while rest:
                bit = rest & -rest
                markers[bit.bit_length() - 1] |= marker
                rest ^= bit
        gain_tables = []
        for chunk in range((self.universe + 3) // 4):
            table = [0] * 16
            for value in range(1, 16):
                bit = value & -value
                element = chunk * 4 + bit.bit_length() - 1
                table[value] = table[value ^ bit] + (
                    markers[element] if element < self.universe else 0
                )
            gain_tables.append(table)
        width = len(subsets)
        cover = self.cover
        conflict = self.conflict
        failed = {}

        def search(uncovered, k):
            if not uncovered:
                return True
            if k == 0:
                return False
            needed = uncovered.bit_count()
            packed_gains = 0
            rest = uncovered
            chunk = 0
            while rest:
                packed_gains += gain_tables[chunk][rest & 15]
                rest >>= 4
                chunk += 1
            gains = sorted(packed_gains.to_bytes(width, "little"), reverse=True)
            if gains[0] == needed:
                return True
            if sum(gains[:k]) < needed:
                failed[uncovered] = k
                return False
            # Dual-weight bound on the remainder.
            weight = 0.0
            rest = uncovered
            chunk = 0
            while rest:
                weight += tables[chunk][rest & 255]
                if weight > k + 1e-9:
                    return False
                rest >>= 8
                chunk += 1
            if failed.get(uncovered, -1) >= k:
                return False
            # Packing bound on the remainder.
            rest = uncovered
            packed = 0
            while rest:
                bit = rest & -rest
                packed += 1
                if packed > k:
                    failed[uncovered] = k
                    return False
                rest &= ~conflict[bit.bit_length() - 1]
            # Branch on the uncovered element in the fewest subsets.
            branch = -1
            fewest = 10 ** 9
            rest = uncovered
            while rest:
                bit = rest & -rest
                element = bit.bit_length() - 1
                if len(cover[element]) < fewest:
                    fewest = len(cover[element])
                    branch = element
                rest ^= bit
            tried = []
            candidates = [m for _, m in sorted(
                (-(m & uncovered).bit_count(), m) for m in cover[branch]
            )]
            for mask in candidates:
                gain_mask = mask & uncovered
                if any(gain_mask | seen == seen for seen in tried):
                    continue
                tried.append(gain_mask)
                if search(uncovered & ~mask, k - 1):
                    return True
            failed[uncovered] = k
            return False

        for k in range(lower, upper):
            if search(self.full, k):
                return k
        return upper


def run_batch(data):
    """Answer every instance in one input batch, one line each."""
    tokens = data.split()
    if not tokens:
        return ""
    numbers = list(map(int, tokens))
    cursor = 1
    lines = []
    for _ in range(numbers[0]):
        universe = numbers[cursor]
        count = numbers[cursor + 1]
        cursor += 2
        masks = []
        for _ in range(count):
            size = numbers[cursor]
            cursor += 1
            mask = 0
            for element in numbers[cursor:cursor + size]:
                mask |= 1 << element
            cursor += size
            masks.append(mask)
        lines.append(str(Instance(universe, masks).solve()))
    return "\n".join(lines) + "\n"


def main():
    args = sys.argv[1:]
    if len(args) >= 2:
        with open(args[0], "rb") as source:
            payload = source.read()
        with open(args[1], "w") as sink:
            sink.write(run_batch(payload))
        return
    try:
        inputs = [name for name in os.listdir("/input") if name.endswith(".in")]
    except OSError:
        inputs = []
    if not inputs:
        sys.stdout.write(run_batch(sys.stdin.buffer.read()))
        return
    os.makedirs("/output", exist_ok=True)
    for name in inputs:
        with open(os.path.join("/input", name), "rb") as source:
            payload = source.read()
        target = os.path.join("/output", name[:-3] + ".out")
        with open(target, "w") as sink:
            sink.write(run_batch(payload))


if __name__ == "__main__":
    main()
