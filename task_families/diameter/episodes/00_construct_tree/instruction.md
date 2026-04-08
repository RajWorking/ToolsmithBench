# Episode 00 — Construct The Tree

The file `/assets/tree.txt` contains a tree. The first line is `N`. The
next `N-1` lines are undirected edges `u v`, with nodes labeled `1..N`.

Construct the tree and write `/work/answer.json` with exactly this shape:

```json
{"n": N, "adjacency": {"1": [...], "2": [...], "...": [...]} }
```

Requirements:
- Use string keys for node ids inside `adjacency`.
- Sort every neighbor list in ascending order.
- Do not add extra keys.
