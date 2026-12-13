/* Per-node NON-induced counts of the 15 orbits of the 2-4 node graphlets (Przulj 2007 numbering).
 * cafa5het/graphlets.py compiles this file, writes the edges, runs it and converts the counts to induced orbit counts.
 *
 *   orbits <edges.bin> <out.bin>
 *   edges.bin: int64 n, int64 m, then m pairs of int32 (u, v) with 0 <= u < v < n, no pair twice
 *   out.bin:   n x 15 int64, row-major: N0..N14 for every node
 *
 * N_i(v) = number of (not necessarily induced) subgraphs on 2-4 nodes, isomorphic to graphlet orbit i's graphlet, in which
 * v sits in orbit i. With c(x, y) = common neighbours of the edge (x, y), t(v) = triangles at v, S1(v) = sum over
 * neighbours a of (d(a) - 1):
 *   N0 = d                  N1 = S1                    N2 = C(d, 2)               N3 = t
 *   N4 = sum_a S1(a) - d(d - 1) - 2t                    N5 = (d - 1) S1 - 2t       N6 = sum_a C(d(a) - 1, 2)
 *   N7 = C(d, 3)            N8 = sum_{b != v} C(codeg(v, b), 2)                  N9 = sum_a (t(a) - c(v, a))
 *   N10 = sum_a c(v, a) (d(a) - 2)                      N11 = t (d - 2)
 *   N12 = sum over triangles (v, x, y) of (c(x, y) - 1)  N13 = sum_a C(c(v, a), 2)    N14 = 4-cliques at v
 * One pass over the edges finds c(x, y), and for every edge its common neighbours W: the edges inside W are the 4-cliques
 * on the edge, and c(x, y) is added to every w in W (N12). Time about sum_v d(v)^2 plus the 4-clique search. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t i64;

static i64 c2(i64 x) { return x < 2 ? 0 : x * (x - 1) / 2; }
static i64 c3(i64 x) { return x < 3 ? 0 : x * (x - 1) * (x - 2) / 6; }

static int cmp_int(const void *a, const void *b) {
  int x = *(const int *)a, y = *(const int *)b;
  return (x > y) - (x < y);
}

/* position of w in the sorted neighbour list of u, or -1 */
static i64 find(const i64 *ptr, const int *adj, int u, int w) {
  i64 lo = ptr[u], hi = ptr[u + 1] - 1;
  while (lo <= hi) {
    i64 mid = (lo + hi) >> 1;
    int x = adj[mid];
    if (x == w) return mid;
    if (x < w) lo = mid + 1; else hi = mid - 1;
  }
  return -1;
}

static void *xcalloc(size_t n, size_t s) {
  void *p = calloc(n ? n : 1, s);
  if (!p) { fprintf(stderr, "orbits: out of memory\n"); exit(3); }
  return p;
}

int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: orbits <edges.bin> <out.bin>\n"); return 2; }
  FILE *f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 2; }
  i64 n, m;
  if (fread(&n, 8, 1, f) != 1 || fread(&m, 8, 1, f) != 1 || n < 0 || m < 0) { fprintf(stderr, "orbits: bad header\n"); return 2; }
  int *eu = xcalloc(m, sizeof(int)), *ev = xcalloc(m, sizeof(int));
  for (i64 e = 0; e < m; e++) {
    int uv[2];
    if (fread(uv, 4, 2, f) != 2) { fprintf(stderr, "orbits: truncated edge list\n"); return 2; }
    if (uv[0] < 0 || uv[1] >= n || uv[0] >= uv[1]) { fprintf(stderr, "orbits: edge %lld is not 0 <= u < v < n\n", (long long)e); return 2; }
    eu[e] = uv[0]; ev[e] = uv[1];
  }
  fclose(f);

  /* sorted CSR adjacency */
  i64 *deg = xcalloc(n, sizeof(i64)), *ptr = xcalloc(n + 1, sizeof(i64));
  for (i64 e = 0; e < m; e++) { deg[eu[e]]++; deg[ev[e]]++; }
  for (i64 v = 0; v < n; v++) ptr[v + 1] = ptr[v] + deg[v];
  int *adj = xcalloc(2 * m, sizeof(int));
  i64 *fill = xcalloc(n, sizeof(i64));
  for (i64 e = 0; e < m; e++) {
    adj[ptr[eu[e]] + fill[eu[e]]++] = ev[e];
    adj[ptr[ev[e]] + fill[ev[e]]++] = eu[e];
  }
  free(fill); free(eu); free(ev);
  for (i64 v = 0; v < n; v++) {
    qsort(adj + ptr[v], (size_t)deg[v], sizeof(int), cmp_int);
    for (i64 k = ptr[v] + 1; k < ptr[v + 1]; k++)
      if (adj[k] == adj[k - 1]) { fprintf(stderr, "orbits: edge (%lld, %d) listed twice\n", (long long)v, adj[k]); return 2; }
  }

  /* one pass over the edges: c(x, y), N12 contributions, 4-cliques per edge */
  i64 *tri = xcalloc(2 * m, sizeof(i64)); /* c(v, adj[k]) at every position k */
  i64 *acc12 = xcalloc(n, sizeof(i64)), *k4 = xcalloc(n, sizeof(i64));
  int *W = xcalloc(n, sizeof(int));
  i64 *mark = xcalloc(n, sizeof(i64));
  i64 stamp = 0;
  for (int v = 0; v < n; v++) {
    for (i64 k = ptr[v]; k < ptr[v + 1]; k++) {
      int u = adj[k];
      if (u < v) continue;
      i64 a = ptr[v], ae = ptr[v + 1], b = ptr[u], be = ptr[u + 1], nw = 0;
      while (a < ae && b < be) {
        if (adj[a] < adj[b]) a++;
        else if (adj[a] > adj[b]) b++;
        else { W[nw++] = adj[a]; a++; b++; }
      }
      tri[k] = nw;
      tri[find(ptr, adj, u, v)] = nw;
      if (nw == 0) continue;
      stamp++;
      for (i64 i = 0; i < nw; i++) { mark[W[i]] = stamp; acc12[W[i]] += nw; }
      i64 inside = 0; /* edges with both ends in W */
      for (i64 i = 0; i < nw; i++) {
        int w = W[i];
        double scan = (double)deg[w], search = (double)(nw - i - 1) * (log2((double)deg[w] + 1.0) + 1.0);
        if (scan <= search) {
          for (i64 q = ptr[w]; q < ptr[w + 1]; q++)
            if (adj[q] > w && mark[adj[q]] == stamp) inside++;
        } else {
          for (i64 j = i + 1; j < nw; j++)
            if (find(ptr, adj, w, W[j]) >= 0) inside++;
        }
      }
      k4[v] += inside; k4[u] += inside;
    }
  }
  free(W); free(mark);

  i64 *t = xcalloc(n, sizeof(i64)), *S1 = xcalloc(n, sizeof(i64));
  for (i64 v = 0; v < n; v++) {
    i64 s = 0, s1 = 0;
    for (i64 k = ptr[v]; k < ptr[v + 1]; k++) { s += tri[k]; s1 += deg[adj[k]] - 1; }
    t[v] = s / 2; S1[v] = s1;
  }

  i64 *out = xcalloc((size_t)n * 15, sizeof(i64));
  int *cnt = xcalloc(n, sizeof(int)), *touched = xcalloc(n, sizeof(int));
  for (int v = 0; v < n; v++) {
    i64 d = deg[v], *o = out + (size_t)v * 15;
    i64 sumS1 = 0, n6 = 0, n9 = 0, n10 = 0, n13 = 0, n8 = 0;
    int nt = 0;
    for (i64 k = ptr[v]; k < ptr[v + 1]; k++) {
      int a = adj[k];
      sumS1 += S1[a];
      n6 += c2(deg[a] - 1);
      n9 += t[a] - tri[k];
      n10 += tri[k] * (deg[a] - 2);
      n13 += c2(tri[k]);
      for (i64 q = ptr[a]; q < ptr[a + 1]; q++) {
        int b = adj[q];
        if (b == v) continue;
        if (cnt[b]++ == 0) touched[nt++] = b;
      }
    }
    for (int i = 0; i < nt; i++) { n8 += c2(cnt[touched[i]]); cnt[touched[i]] = 0; }
    o[0] = d; o[1] = S1[v]; o[2] = c2(d); o[3] = t[v];
    o[4] = sumS1 - d * (d - 1) - 2 * t[v];
    o[5] = (d - 1) * S1[v] - 2 * t[v];
    o[6] = n6; o[7] = c3(d); o[8] = n8; o[9] = n9; o[10] = n10;
    o[11] = t[v] * (d - 2);
    o[12] = acc12[v] - t[v];
    o[13] = n13;
    if (k4[v] % 3) { fprintf(stderr, "orbits: internal error, 4-clique count of node %d not a multiple of 3\n", v); return 4; }
    o[14] = k4[v] / 3;
    if (d == 0) memset(o, 0, 15 * sizeof(i64));
  }
  FILE *g = fopen(argv[2], "wb");
  if (!g) { perror(argv[2]); return 2; }
  if (fwrite(out, sizeof(i64), (size_t)n * 15, g) != (size_t)n * 15) { fprintf(stderr, "orbits: write failed\n"); return 2; }
  fclose(g);
  return 0;
}
