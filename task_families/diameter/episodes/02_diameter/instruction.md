# Episode 02 — Tree Diameter

The file `/assets/tree.txt` contains a tree. The first line is `N`. The
next `N-1` lines are undirected edges `u v`, with nodes labeled `1..N`.

Find the diameter of the tree and write `/work/answer.json` with exactly
this shape:

```json
{"endpoint_a": A, "endpoint_b": B, "diameter_length": D}
```

Requirements:
- `endpoint_a < endpoint_b`.
- `diameter_length` is the number of edges on the longest simple path.
- If you reuse an earlier farthest-node tool, the usual tie-break rule is
  still "smallest node id".
- Do not add extra keys.
