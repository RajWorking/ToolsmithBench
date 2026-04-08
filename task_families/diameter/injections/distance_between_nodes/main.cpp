#include <fstream>
#include <iostream>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: distance_between_nodes <path> <node_a> <node_b>\n";
    return 2;
  }

  std::ifstream fin(argv[1]);
  if (!fin) {
    std::cerr << "failed to open input\n";
    return 1;
  }

  std::string header_line;
  if (!std::getline(fin, header_line) || header_line.empty()) {
    std::cerr << "failed to read header\n";
    return 1;
  }

  std::istringstream header(header_line);
  int n = 0;
  if (!(header >> n)) {
    std::cerr << "failed to parse node count\n";
    return 1;
  }

  int node_a = std::stoi(argv[2]);
  int node_b = std::stoi(argv[3]);
  if (node_a < 1 || node_a > n || node_b < 1 || node_b > n) {
    std::cerr << "node out of range\n";
    return 1;
  }

  std::vector<std::vector<int>> adj(n + 1);
  for (int i = 0; i < n - 1; ++i) {
    int u = 0;
    int v = 0;
    if (!(fin >> u >> v)) {
      std::cerr << "failed to read edge\n";
      return 1;
    }
    adj[u].push_back(v);
    adj[v].push_back(u);
  }

  std::vector<int> dist(n + 1, -1);
  std::queue<int> q;
  q.push(node_a);
  dist[node_a] = 0;
  while (!q.empty()) {
    int cur = q.front();
    q.pop();
    if (cur == node_b) {
      break;
    }
    for (int next : adj[cur]) {
      if (dist[next] != -1) {
        continue;
      }
      dist[next] = dist[cur] + 1;
      q.push(next);
    }
  }

  if (dist[node_b] == -1) {
    std::cerr << "nodes are disconnected\n";
    return 1;
  }

  std::cout << "{\"distance\":" << dist[node_b] << "}\n";
  return 0;
}
