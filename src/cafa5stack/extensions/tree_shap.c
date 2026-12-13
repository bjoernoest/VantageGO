/* Exact TreeSHAP (Lundberg et al. 2020, Algorithm 2, "path-dependent" feature perturbation) for a sum of binary trees.
 * Built and called by tree_shap.py through ctypes; tree_shap.py also has the same algorithm in Python for testing.
 *
 * Trees are given as flat node arrays, concatenated over trees (node indices are local to their tree):
 *   left, right   child index (-1 at leaves)      feature   split feature (-1 at leaves)
 *   thr           numeric threshold (x <= thr goes left)     miss_left 1 if a missing value goes left
 *   cover         training count of the node      value     leaf value (ignored at inner nodes)
 * tree_start[t] .. tree_start[t+1]-1 are the nodes of tree t; tree_depth[t] its maximum depth.
 * phi (n x p) receives the summed Shapley values of all trees (not zeroed here).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int d; double z, o, w; } PE;

static void extend(PE *p, int ud, double z, double o, int d) {
  p[ud].d = d; p[ud].z = z; p[ud].o = o; p[ud].w = ud == 0 ? 1.0 : 0.0;
  for (int i = ud - 1; i >= 0; i--) {
    p[i + 1].w += o * p[i].w * (i + 1) / (double)(ud + 1);
    p[i].w = z * p[i].w * (ud - i) / (double)(ud + 1);
  }
}

static void unwind(PE *p, int ud, int pi) {
  const double o = p[pi].o, z = p[pi].z;
  double n = p[ud].w;
  for (int i = ud - 1; i >= 0; i--) {
    if (o != 0) {
      const double t = p[i].w;
      p[i].w = n * (ud + 1) / ((i + 1) * o);
      n = t - p[i].w * z * (ud - i) / (double)(ud + 1);
    } else {
      p[i].w = p[i].w * (ud + 1) / (z * (ud - i));
    }
  }
  for (int i = pi; i < ud; i++) { p[i].d = p[i + 1].d; p[i].z = p[i + 1].z; p[i].o = p[i + 1].o; }
}

static double unwound_sum(const PE *p, int ud, int pi) {
  const double o = p[pi].o, z = p[pi].z;
  double n = p[ud].w, total = 0;
  if (o != 0) {
    for (int i = ud - 1; i >= 0; i--) {
      const double t = n / ((i + 1) * o);
      total += t;
      n = p[i].w - t * z * (ud - i);
    }
  } else {
    for (int i = ud - 1; i >= 0; i--) total += p[i].w / (z * (ud - i));
  }
  return total * (ud + 1);
}

typedef struct {
  const int *left, *right, *feature, *miss_left;
  const double *thr, *cover, *value;
  const double *x;   /* one row */
  double *phi;       /* one row */
} Tree;

static void recurse(const Tree *t, int node, PE *parent, int ud, double pz, double po, int pd) {
  PE *p = parent + ud + 1;
  memcpy(p, parent, sizeof(PE) * (ud + 1));
  extend(p, ud, pz, po, pd);
  if (t->left[node] < 0) {
    for (int i = 1; i <= ud; i++) {
      const double w = unwound_sum(p, ud, i);
      t->phi[p[i].d] += w * (p[i].o - p[i].z) * t->value[node];
    }
    return;
  }
  const int f = t->feature[node];
  const double xv = t->x[f];
  const int go_left = isnan(xv) ? t->miss_left[node] : xv <= t->thr[node];
  const int hot = go_left ? t->left[node] : t->right[node], cold = go_left ? t->right[node] : t->left[node];
  const double c = t->cover[node] > 0 ? t->cover[node] : 1.0;
  double iz = 1, io = 1;
  int k = 0;
  for (; k <= ud; k++) if (p[k].d == f) break;
  if (k != ud + 1) { iz = p[k].z; io = p[k].o; unwind(p, ud, k); ud -= 1; }
  recurse(t, hot, p, ud + 1, t->cover[hot] / c * iz, io, f);
  recurse(t, cold, p, ud + 1, t->cover[cold] / c * iz, 0, f);
}

/* returns 0 on success, 1 if out of memory */
int tree_shap(int n, int p, const double *x, int n_trees, const int *tree_start, const int *tree_depth,
              const int *left, const int *right, const int *feature, const int *miss_left, const double *thr,
              const double *cover, const double *value, double *phi) {
  int maxd = 0;
  for (int t = 0; t < n_trees; t++) if (tree_depth[t] > maxd) maxd = tree_depth[t];
  const size_t cap = (size_t)(maxd + 2) * (maxd + 3) / 2 + 4;
  PE *buf = malloc(sizeof(PE) * cap);
  if (!buf) return 1;
  for (int r = 0; r < n; r++) {
    for (int t = 0; t < n_trees; t++) {
      const int s = tree_start[t];
      Tree tr = {left + s, right + s, feature + s, miss_left + s, thr + s, cover + s, value + s, x + (size_t)r * p,
                 phi + (size_t)r * p};
      recurse(&tr, 0, buf, 0, 1.0, 1.0, -1);
    }
  }
  free(buf);
  return 0;
}
