# Episode 03 — Merge Two Trees With Minimum Diameter

The directory `/assets` contains two trees:

- `/assets/tree_a.txt`
- `/assets/tree_b.txt`

Each file uses the same format as earlier episodes: the first line is `N`
and the next `N-1` lines are undirected edges `u v`, with nodes labeled
`1..N`.

Connect exactly one node from the first tree to exactly one node from the
second tree so that the diameter of the final merged tree is as small as
possible.

Write `/work/answer.json` with exactly this shape:

```json
{"min_diameter": D}
```

Requirements:
- Return only the minimum possible diameter, not the chosen edge.
- Use the mathematically correct minimum over all possible connecting edges.
- Do not add extra keys.
