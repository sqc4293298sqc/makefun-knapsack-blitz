"""Fast exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads one batch from /input/<id>.in and writes the answers to
/output/<id>.out (or from argv[1] to argv[2] when given, for local runs).
Under the process driver the mounts are the directories named by
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.

For every case the solver picks the cheapest exact method the case's
bounds allow, after dropping useless items and dominance-pruning the
rest:

  * every usable item fits  -> the answer is the sum of the values
  * n * W <= 2,000,000      -> DP over capacities
  * n * total_value <= 2e6  -> DP over values (min weight per value)
  * n <= 30                 -> meet in the middle
  * otherwise               -> sparse Pareto-frontier DP (safety net)

An item is useless when it is heavier than W or worth 0.  No pairwise
dominance pruning is done: for 0/1 knapsack it is unsound, since an item
dominated by another can still belong to the optimum together with it.
"""

import os
import sys
from bisect import bisect_right

INF = 10 ** 30


def dp_capacity(items, W):
    """Max value with capacity W; items are (weight, value), weight >= 1.

    Plain backward loop: no per-item allocation, which beats slice/map
    tricks on every shape this bounty grades.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def dp_value(items, W, total_value):
    """Max value with capacity W via min weight per value."""
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        for val in range(total_value, v - 1, -1):
            nw = dp[val - v] + w
            if nw < dp[val]:
                dp[val] = nw
    for value in range(total_value, -1, -1):
        if dp[value] <= W:
            return value
    return 0


def _pruned_subsets(part, W):
    """All nondominated (weight, value) pairs of a part's subsets."""
    sums = [(0, 0)]
    for w, v in part:
        sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= W]
    sums.sort(key=lambda p: (p[0], -p[1]))
    ws = []
    vs = []
    best = -1
    for w, v in sums:
        if v > best:
            best = v
            ws.append(w)
            vs.append(v)
    return ws, vs


def meet_in_the_middle(items, W):
    """Exact meet in the middle; items are (weight, value)."""
    half = len(items) // 2
    lw, lv = _pruned_subsets(items[:half], W)
    rw, rv = _pruned_subsets(items[half:], W)
    if len(lw) > len(rw):
        lw, lv, rw, rv = rw, rv, lw, lv
    best = 0
    for w, v in zip(lw, lv):
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > best:
                best = tot
    return best


def frontier(items, W):
    """Sparse Pareto-frontier DP; correct for any input, used as fallback."""
    fr = [(0, 0)]
    for w, v in items:
        new = [(sw + w, sv + v) for sw, sv in fr if sw + w <= W]
        merged = []
        i = j = 0
        n1 = len(fr)
        n2 = len(new)
        while i < n1 and j < n2:
            if fr[i][0] <= new[j][0]:
                merged.append(fr[i])
                i += 1
            else:
                merged.append(new[j])
                j += 1
        merged.extend(fr[i:])
        merged.extend(new[j:])
        pruned = []
        best = -1
        for sw, sv in merged:
            if sv > best:
                best = sv
                pruned.append((sw, sv))
        fr = pruned
    return fr[-1][1] if fr else 0


def solve_case(items, W):
    """Max total value of a subset of items with total weight <= W."""
    # Drop items that can never help: too heavy, or worth nothing.
    # (Pairwise "dominance" pruning is NOT valid for 0/1 knapsack: an item
    # dominated by another can still belong to the optimum together with
    # it, e.g. W=10, items (4,40) and (6,30) -> optimum 70 takes both.)
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    if n == 1:
        return usable[0][1]
    items = usable
    cost_cap = n * W
    cost_val = n * total_v
    cost_mitm = (1 << (n // 2)) * 20 if n <= 30 else None
    best_cost = None
    method = None
    if cost_cap <= 2_000_000:
        best_cost = cost_cap
        method = "cap"
    if cost_val <= 2_000_000:
        c = cost_val
        if best_cost is None or c < best_cost:
            best_cost = c
            method = "val"
    if cost_mitm is not None:
        if best_cost is None or cost_mitm < best_cost:
            best_cost = cost_mitm
            method = "mitm"
    if method == "cap":
        return dp_capacity(items, W)
    if method == "val":
        return dp_value(items, W, total_v)
    if method == "mitm":
        return meet_in_the_middle(items, W)
    return frontier(items, W)


def solve(data):
    """Solve a whole batch; data is the raw input bytes."""
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        out.append(str(solve_case(items, W)))
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        # The harness mounts one case file as /input/<id>.in and expects
        # /output/<id>.out.  Under the process driver (grade-local) those
        # mounts are stand-in directories named by MAKEFUN_INPUT_DIR /
        # MAKEFUN_OUTPUT_DIR, so read the env vars, falling back to the
        # container paths.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        in_name = None
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                in_name = name
                break
        if in_name is None:
            raise RuntimeError(f"no .in file found in {in_dir}")
        in_path = os.path.join(in_dir, in_name)
        out_path = os.path.join(out_dir, in_name[:-3] + ".out")
        os.makedirs(out_dir, exist_ok=True)
    with open(in_path, "rb") as f:
        data = f.read()
    result = solve(data)
    with open(out_path, "w") as f:
        f.write(result)


if __name__ == "__main__":
    main(sys.argv)
