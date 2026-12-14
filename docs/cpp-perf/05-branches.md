# 5. Branches

Full program: [05_branches.cpp](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/05_branches.cpp)

A CPU guesses which way each branch goes and keeps executing down the guessed path. A
wrong guess throws away that work: typically 10–20 cycles. A branch on random data is
wrong half the time.

![Branch results](../assets/img/cpp-perf/branches.png)

## The experiment

Sum the bytes `>= 128` in 1 M random bytes, then the same bytes sorted:

```cpp
if (d[i] >= 128) s += d[i];          // branch: 3.05 ns/elem random, 0.45 sorted (6.7x)

long keep = -long(d[i] >= 128);      // branchless: 0 or all ones
s += keep & d[i];                    // 0.34 ns/elem either way

if (d[i] >= 128) s += d[i];          // same source, compiler free to vectorize: 0.29-0.30
```

To measure a real branch, the first version is compiled with if-conversion and
vectorization turned off. The random case pays about 2.6 ns per element more than the
sorted one; with half the guesses wrong, that is about 5 ns (roughly 17 cycles) per miss.

**Left alone, GCC at `-O3` already removes this branch**: it uses a
vector compare and select (the third pair of bars). That is why the classic "sorted array is
faster" demo often shows no difference on a modern compiler. Check the assembly before
rewriting code by hand.

## When to act

- Branches that almost always go the same way (error checks, loop exits) are nearly free.
  Don't touch them.
- Data-dependent branches in hot loops (comparisons, filters, binary search, tree walks) are
  the expensive ones. Look for `branch-misses` in `perf stat`.
- **Fixes, in order:** let the compiler vectorize; write a select (`c ? a : b` on plain
  values usually becomes a conditional move); use arithmetic masks; sort or partition the
  data so equal cases are together.
- `[[likely]]` / `[[unlikely]]` move code around for the instruction cache. They do not
  train the predictor, and do not fix unpredictable data.

**On the GPU:** there is no branch predictor. Instead, when threads in one warp disagree,
the warp runs *both* paths with some lanes masked off ("divergence"). The fix is the same:
compute with selects, or regroup data so a warp agrees. See the
[execution model](../notes/01-execution-model.md).
