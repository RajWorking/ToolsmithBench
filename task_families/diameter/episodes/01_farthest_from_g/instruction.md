# Episode 01 — Farthest From G

The file `/assets/tree.txt` contains a tree. The first line is `N G`. The
next `N-1` lines are undirected edges `u v`, with nodes labeled `1..N`.

Find the node farthest from `G` and write `/work/answer.json` with exactly
this shape:

```json
{"node": X, "distance": D}
```

Requirements:
- `distance` is the number of edges on the shortest path.
- If multiple nodes are tied for the maximum distance, choose the smallest
  node id.
- Do not add extra keys.
