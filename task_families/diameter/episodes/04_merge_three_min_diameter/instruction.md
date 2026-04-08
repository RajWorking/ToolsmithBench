# Episode 04 — Merge Three Trees With Minimum Diameter

The directory `/assets` contains three trees:

- `/assets/tree_a.txt`
- `/assets/tree_b.txt`
- `/assets/tree_c.txt`

Each file uses the same format as earlier episodes: the first line is `N`
and the next `N-1` lines are undirected edges `u v`, with nodes labeled
`1..N`.

Connect the three trees using exactly two new edges so that the diameter of
the final merged tree is as small as possible.

Write `/work/answer.json` with exactly this shape:

```json
{"min_diameter": D}
```

Requirements:
- Return only the minimum possible diameter, not the chosen edges.
- The answer is the minimum over the three binary merge orders:
  `merge(merge(T1, T2), T3)`, `merge(merge(T1, T3), T2)`, and
  `merge(merge(T2, T3), T1)`.
- Do not add extra keys.
