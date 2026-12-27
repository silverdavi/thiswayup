/* thiswayup engine: shrinks a picture and runs the network on its four turns.
   One file, no libraries. The browser demo is built from it too.
   In Python it is loaded as a small extension but called through ctypes, so other threads keep running. */
#ifndef TWU_NO_PYTHON
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

enum {
  SIDE = 224,        /* the network looks at pictures of this size */
  BINS = 30,         /* scores for each turn: one per 3 degrees of tilt, from -45 to 45 */
  BLOCK = 16,        /* weights are stored in blocks of this many outputs */
  WIDE = 576,        /* most channels anywhere */
  NUMBERS = 938262, /* in net.bin */
  LAYERS = 64
};

/* ---- The two inner loops, once for each kind of processor ----

   point: n pixels with ci numbers each, times a table, gives 16 numbers for each pixel.
   deep:  every channel has its own small filter: adds up k places for c channels (a multiple of 8). */

typedef void point_fn(const float *x, int n, int ci, const float *w, float *out, int step);
typedef void deep_fn(const float *x, const int32_t *at, int k, int c, const float *w, const float *bias, float *out);

#define KERNELS(NAME, ATTR, VEC, LANES, LOAD, STORE, SPREAD, FMA)                                                    \
  ATTR static void point_##NAME(const float *x, int n, int ci, const float *w, float *out, int step) {               \
    enum { P = BLOCK / LANES };                                                                                      \
    const float *bias = w + (size_t)ci * BLOCK;                                                                      \
    int i = 0;                                                                                                       \
    for (; i + 6 <= n; i += 6, x += 6 * (size_t)ci, out += 6 * (size_t)step) {                                       \
      VEC a[6][P];                                                                                                   \
      for (int r = 0; r < 6; r++) for (int p = 0; p < P; p++) a[r][p] = LOAD(bias + p * LANES);                      \
      for (int j = 0; j < ci; j++) {                                                                                 \
        VEC u[P];                                                                                                    \
        for (int p = 0; p < P; p++) u[p] = LOAD(w + (size_t)j * BLOCK + p * LANES);                                  \
        for (int r = 0; r < 6; r++) {                                                                                \
          VEC s = SPREAD(x[(size_t)r * ci + j]);                                                                     \
          for (int p = 0; p < P; p++) a[r][p] = FMA(a[r][p], s, u[p]);                                               \
        }                                                                                                            \
      }                                                                                                              \
      for (int r = 0; r < 6; r++) for (int p = 0; p < P; p++) STORE(out + (size_t)r * step + p * LANES, a[r][p]);    \
    }                                                                                                                \
    for (; i < n; i++, x += ci, out += step) {                                                                       \
      VEC a[P];                                                                                                      \
      for (int p = 0; p < P; p++) a[p] = LOAD(bias + p * LANES);                                                     \
      for (int j = 0; j < ci; j++) {                                                                                 \
        VEC s = SPREAD(x[j]);                                                                                        \
        for (int p = 0; p < P; p++) a[p] = FMA(a[p], s, LOAD(w + (size_t)j * BLOCK + p * LANES));                    \
      }                                                                                                              \
      for (int p = 0; p < P; p++) STORE(out + p * LANES, a[p]);                                                      \
    }                                                                                                                \
  }                                                                                                                  \
  ATTR static void deep_##NAME(const float *x, const int32_t *at, int k, int c, const float *w, const float *bias,   \
                               float *out) {                                                                         \
    enum { P = 8 / LANES };                                                                                          \
    for (int j = 0; j < c; j += 8) {                                                                                 \
      VEC a[P];                                                                                                      \
      for (int p = 0; p < P; p++) a[p] = LOAD(bias + j + p * LANES);                                                 \
      for (int t = 0; t < k; t++)                                                                                    \
        for (int p = 0; p < P; p++)                                                                                  \
          a[p] = FMA(a[p], LOAD(x + at[t] + j + p * LANES), LOAD(w + (size_t)t * c + j + p * LANES));                \
      for (int p = 0; p < P; p++) STORE(out + j + p * LANES, a[p]);                                                  \
    }                                                                                                                \
  }

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define FMA_NEON(a, b, c) vfmaq_f32(a, b, c)
KERNELS(base, , float32x4_t, 4, vld1q_f32, vst1q_f32, vdupq_n_f32, FMA_NEON)
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define FMA_WASM(a, b, c) wasm_f32x4_add(a, wasm_f32x4_mul(b, c))
KERNELS(base, , v128_t, 4, wasm_v128_load, wasm_v128_store, wasm_f32x4_splat, FMA_WASM)
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define TWU_X86
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define AVX2
#else
#define AVX2 __attribute__((target("avx2,fma")))
#endif
#define FMA_SSE(a, b, c) _mm_add_ps(a, _mm_mul_ps(b, c))
#define FMA_AVX(a, b, c) _mm256_fmadd_ps(b, c, a)
KERNELS(base, , __m128, 4, _mm_loadu_ps, _mm_storeu_ps, _mm_set1_ps, FMA_SSE)
KERNELS(avx2, AVX2, __m256, 8, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps, FMA_AVX)
#else
#define LOAD_1(p) (*(p))
#define STORE_1(p, v) (*(p) = (v))
#define SPREAD_1(v) (v)
#define FMA_1(a, b, c) ((a) + (b) * (c))
KERNELS(base, , float, 1, LOAD_1, STORE_1, SPREAD_1, FMA_1)
#endif

/* 1 if this processor (and the system it runs) can use the faster loops for newer x86 chips. */
static int newer_x86(void) {
#if defined(TWU_X86) && defined(_MSC_VER) && !defined(__clang__)
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return 0;
  __cpuidex(r, 1, 0);
  if (!(r[2] >> 12 & 1) || !(r[2] >> 27 & 1) || !(r[2] >> 28 & 1) || (_xgetbv(0) & 6) != 6) return 0;
  __cpuidex(r, 7, 0);
  return r[1] >> 5 & 1;
#elif defined(TWU_X86)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return 0;
#endif
}

/* ---- The network: MobileNetV3-small with its own head ---- */

typedef struct { int side, k, step, in, mid, out, squeeze, hard; } Stage;
static const Stage STAGES[11] = {
    {112, 3, 2, 16, 16, 16, 8, 0},   {56, 3, 2, 16, 72, 24, 0, 0},    {28, 3, 1, 24, 88, 24, 0, 0},
    {28, 5, 2, 24, 96, 40, 24, 1},   {14, 5, 1, 40, 240, 40, 64, 1},  {14, 5, 1, 40, 240, 40, 64, 1},
    {14, 5, 1, 40, 120, 48, 32, 1},  {14, 5, 1, 48, 144, 48, 40, 1},  {14, 5, 2, 48, 288, 96, 72, 1},
    {7, 5, 1, 96, 576, 96, 144, 1},  {7, 5, 1, 96, 576, 96, 144, 1}};

typedef struct {
  float *memory;
  const float *at[LAYERS]; /* where each layer's numbers start, in order */
  point_fn *point;
  deep_fn *deep;
} Net;

static float from_half(const uint8_t *p) {
  uint32_t h = (uint32_t)p[0] | (uint32_t)p[1] << 8, e = h >> 10 & 31, m = h & 1023;
  float v = e ? ldexpf((float)(1024 + m), (int)e - 25) : ldexpf((float)m, -24);
  return h >> 15 ? -v : v;
}

/* Reads a table of ci x co numbers and co more to add, and stores it in blocks. */
static float *pack(const uint8_t **p, int ci, int co, float *o) {
  for (int b = 0; b < co; b += BLOCK)
    for (int j = 0; j <= ci; j++)
      for (int k = 0; k < BLOCK; k++) *o++ = b + k < co ? from_half(*p + 2 * ((size_t)j * co + b + k)) : 0;
  *p += 2 * (size_t)(ci + 1) * co;
  return o;
}

static float *plain(const uint8_t **p, int n, float *o) {
  for (int i = 0; i < n; i++, *p += 2) *o++ = from_half(*p);
  return o;
}

API void net_free(Net *n) {
  if (n) free(n->memory);
  free(n);
}

/* `bytes` is net.bin. NULL if it has the wrong size or there is no memory. fast 0: only the basic loops (for tests). */
API Net *net_new(const uint8_t *bytes, int64_t size, int fast) {
  if (size != 2 * (int64_t)NUMBERS) return NULL;
  Net *n = calloc(1, sizeof *n);
  if (!n) return NULL;
  float *o = n->memory = malloc(sizeof(float) * (NUMBERS + NUMBERS / 8));
  if (!o) { net_free(n); return NULL; }
  const uint8_t *p = bytes;
  int l = 0;
#define TABLE(ci, co) (n->at[l++] = o, o = pack(&p, ci, co, o))
  TABLE(27, 16);
  for (int s = 0; s < 11; s++) {
    const Stage *t = STAGES + s;
    if (t->mid != t->in) TABLE(t->in, t->mid);
    n->at[l++] = o;
    o = plain(&p, (t->k * t->k + 1) * t->mid, o);
    if (t->squeeze) { TABLE(t->mid, t->squeeze); TABLE(t->squeeze, t->mid); }
    TABLE(t->mid, t->out);
  }
  TABLE(96, WIDE);
  TABLE(WIDE, BINS);
#undef TABLE
  if (p != bytes + size) { net_free(n); return NULL; }
  n->point = point_base;
  n->deep = deep_base;
#ifdef TWU_X86
  if (fast && newer_x86()) { n->point = point_avx2; n->deep = deep_avx2; }
#else
  (void)fast; (void)newer_x86;
#endif
  return n;
}

static void curve(float *x, size_t n, int hard) {
  if (hard) for (size_t i = 0; i < n; i++) { float v = x[i] + 3; v = v < 0 ? 0 : v > 6 ? 6 : v; x[i] *= v * (1.f / 6); }
  else for (size_t i = 0; i < n; i++) x[i] = x[i] > 0 ? x[i] : 0;
}

/* n pixels, ci numbers each -> co numbers each. */
static void table(const Net *net, const float *x, int n, int ci, int co, const float *w, float *out) {
  float part[6 * BLOCK];
  for (int b = 0; b < co; b += BLOCK, w += (size_t)(ci + 1) * BLOCK) {
    if (b + BLOCK <= co) { net->point(x, n, ci, w, out + b, co); continue; }
    for (int i = 0; i < n; i += 6) { /* the last block is wider than the space left for it */
      int m = n - i < 6 ? n - i : 6;
      net->point(x + (size_t)i * ci, m, ci, w, part, BLOCK);
      for (int r = 0; r < m; r++) memcpy(out + (size_t)(i + r) * co + b, part + r * BLOCK, sizeof(float) * (size_t)(co - b));
    }
  }
}

enum { ROOM_A = 112 * 112 * 16, ROOM_B = 56 * 56 * 72, ROOM_P = 60 * 60 * 72 + 114 * 114 * 16, ROOM_R = SIDE * SIDE * 3 };
/* How many floats of scratch memory net_run needs. */
API int net_room(void) { return ROOM_A + 2 * ROOM_B + ROOM_P + 2 * ROOM_R; }

static void one_turn(const Net *net, const float *picture, float *room, float *scores) {
  static const float MEAN[3] = {.485f, .456f, .406f}, SPREAD[3] = {.229f, .224f, .225f};
  float *a = room, *b = a + ROOM_A, *c = b + ROOM_B, *pad = c + ROOM_B;
  const float *const *w = net->at;
  for (int y = 0; y < SIDE; y += 2) { /* first layer: every pixel sees its 3 x 3 neighbours */
    float *q = c;
    for (int x = 0; x < SIDE; x += 2)
      for (int j = -1; j < 2; j++)
        for (int i = -1; i < 2; i++, q += 3) {
          int u = x + i, v = y + j;
          if (u < 0 || v < 0 || u >= SIDE || v >= SIDE) { q[0] = q[1] = q[2] = 0; continue; }
          const float *p = picture + 3 * ((size_t)v * SIDE + u);
          for (int k = 0; k < 3; k++) q[k] = (p[k] - MEAN[k]) / SPREAD[k];
        }
    table(net, c, 112, 27, 16, *w, a + (size_t)y / 2 * 112 * 16);
  }
  w++;
  curve(a, ROOM_A, 1);
  for (int s = 0; s < 11; s++) {
    const Stage *t = STAGES + s;
    int side = t->side, m = t->mid, r = t->k / 2, wide = side + 2 * r, k2 = t->k * t->k, small = side / t->step;
    const float *x = a;
    if (m != t->in) {
      table(net, a, side * side, t->in, m, *w++, b);
      curve(b, (size_t)side * side * m, t->hard);
      x = b;
    }
    memset(pad, 0, sizeof(float) * (size_t)wide * wide * m); /* a border of zeros */
    for (int y = 0; y < side; y++) memcpy(pad + ((size_t)(y + r) * wide + r) * m, x + (size_t)y * side * m, sizeof(float) * (size_t)side * m);
    int32_t at[25];
    for (int i = 0; i < k2; i++) at[i] = (i / t->k * wide + i % t->k) * m;
    for (int y = 0; y < small; y++)
      for (int i = 0; i < small; i++)
        net->deep(pad + ((size_t)y * t->step * wide + i * t->step) * m, at, k2, m, *w, *w + (size_t)k2 * m, c + ((size_t)y * small + i) * m);
    w++;
    size_t n = (size_t)small * small;
    curve(c, n * m, t->hard);
    if (t->squeeze) { /* how much each channel matters in this picture */
      float mean[WIDE] = {0}, few[144], gain[WIDE];
      for (size_t i = 0; i < n; i++) for (int j = 0; j < m; j++) mean[j] += c[i * m + j];
      for (int j = 0; j < m; j++) mean[j] /= (float)n;
      table(net, mean, 1, m, t->squeeze, *w++, few);
      curve(few, (size_t)t->squeeze, 0);
      table(net, few, 1, t->squeeze, m, *w++, gain);
      for (int j = 0; j < m; j++) { float v = gain[j] / 6 + .5f; gain[j] = v < 0 ? 0 : v > 1 ? 1 : v; }
      for (size_t i = 0; i < n; i++) for (int j = 0; j < m; j++) c[i * m + j] *= gain[j];
    }
    if (t->step == 1 && t->in == t->out) {
      table(net, c, (int)n, m, t->out, *w++, b);
      for (size_t i = 0; i < n * t->out; i++) a[i] += b[i];
    } else table(net, c, (int)n, m, t->out, *w++, a);
  }
  table(net, a, 49, 96, WIDE, *w++, b);
  curve(b, 49 * WIDE, 1);
  float sum[WIDE] = {0}; /* half of the channels look only at the top of the picture */
  for (int i = 0; i < 49; i++) for (int j = i < 21 ? 0 : WIDE / 2; j < WIDE; j++) sum[j] += b[i * WIDE + j];
  for (int j = 0; j < WIDE; j++) sum[j] /= j < WIDE / 2 ? 21 : 49;
  table(net, sum, 1, WIDE, BINS, *w, scores);
}

/* view: 224 x 224 x 3, 0 to 1. scores: 120, how likely each angle is, from -45 to 315 degrees anticlockwise. */
API void net_run(const Net *net, const float *view, float *room, float *scores) {
  float *x = room + ROOM_A + 2 * ROOM_B + ROOM_P, *y = x + ROOM_R;
  memcpy(x, view, sizeof(float) * ROOM_R);
  for (int k = 0; k < 4; k++) {
    one_turn(net, x, room, scores + (4 - k) % 4 * BINS);
    if (k == 3) break;
    for (int v = 0; v < SIDE; v++) /* a quarter turn anticlockwise */
      for (int u = 0; u < SIDE; u++) memcpy(y + 3 * ((size_t)v * SIDE + u), x + 3 * ((size_t)u * SIDE + SIDE - 1 - v), 3 * sizeof(float));
    float *t = x; x = y; y = t;
  }
}

/* ---- Shrinking ---- */

/* Smooth weights for making `in` places from `from` into SIDE. Returns how many each one needs. */
static int weigh(double from, double in, int limit, int *first, float **out) {
  double scale = in / SIDE, reach = scale > 1 ? scale : 1;
  int most = (int)ceil(reach) * 2 + 2;
  float *w = *out = malloc(sizeof(float) * (size_t)most * SIDE);
  if (!w) return 0;
  int lowest = (int)floor(from), highest = (int)ceil(from + in);
  if (lowest < 0) lowest = 0;
  if (highest > limit) highest = limit;
  for (int i = 0; i < SIDE; i++, w += most) {
    double mid = from + (i + .5) * scale, sum = 0;
    int a = (int)floor(mid - reach + .5), n = 0;
    if (a < lowest) a = lowest;
    if (a > highest - 1) a = highest - 1;
    first[i] = a;
    for (; n < most; n++) {
      double v = a + n < highest ? 1 - fabs((a + n + .5 - mid) / reach) : 0;
      w[n] = v > 0 ? (float)v : 0;
      sum += w[n];
    }
    if (sum <= 0) { w[0] = 1; sum = 1; }
    for (n = 0; n < most; n++) w[n] = (float)(w[n] / sum);
  }
  return most;
}

/* Part of a picture (px: h x w x c bytes; c 1 grey, 3 colour, 4 colour and transparency) as the network sees it.
   box: left, top, width, height. bgr: colours are stored blue first. Transparent places become white.
   Returns 0 if there is no memory or the picture makes no sense. */
API int net_view(const uint8_t *px, int w, int h, int c, int bgr, const double *box, float *out) {
  int fx[SIDE], fy[SIDE], nx = 0, ny = 0, ok = 0;
  float *wx = NULL, *wy = NULL, *rows = NULL;
  if (!px || w < 1 || h < 1 || (c != 1 && c != 3 && c != 4)) return 0;
  if (!(box[0] >= 0 && box[1] >= 0 && box[2] > 0 && box[3] > 0 && box[0] + box[2] <= w + 1e-6 && box[1] + box[3] <= h + 1e-6)) return 0;
  nx = weigh(box[0], box[2], w, fx, &wx);
  ny = weigh(box[1], box[3], h, fy, &wy);
  if (nx && ny) rows = malloc(sizeof(float) * (size_t)ny * SIDE * 3);
  if (!rows) goto end;
  int have = fy[0]; /* rows before this one are ready, in a ring */
  for (int y = 0; y < SIDE; y++) {
    int last = fy[y] + ny < h ? fy[y] + ny : h;
    if (have < fy[y]) have = fy[y];
    for (; have < last; have++) {
      const uint8_t *p = px + (size_t)have * w * c;
      float *o = rows + (size_t)(have % ny) * SIDE * 3;
      for (int x = 0; x < SIDE; x++, o += 3) {
        const float *k = wx + (size_t)x * nx;
        int n = w - fx[x] < nx ? w - fx[x] : nx;
        float s[3] = {0, 0, 0};
        const uint8_t *q = p + (size_t)fx[x] * c;
        if (c == 1) { for (int i = 0; i < n; i++) s[0] += k[i] * q[i]; s[1] = s[2] = s[0]; }
        else if (c == 3) for (int i = 0; i < n; i++, q += 3) { s[0] += k[i] * q[0]; s[1] += k[i] * q[1]; s[2] += k[i] * q[2]; }
        else for (int i = 0; i < n; i++, q += 4) { float t = k[i] * q[3] / 255.f, e = 255.f * (k[i] - t); s[0] += t * q[0] + e; s[1] += t * q[1] + e; s[2] += t * q[2] + e; }
        o[0] = s[bgr ? 2 : 0]; o[1] = s[1]; o[2] = s[bgr ? 0 : 2];
      }
    }
    float *o = out + (size_t)y * SIDE * 3;
    memset(o, 0, sizeof(float) * SIDE * 3);
    for (int j = fy[y]; j < last; j++) {
      const float *p = rows + (size_t)(j % ny) * SIDE * 3;
      float k = wy[(size_t)y * ny + j - fy[y]] / 255.f;
      if (k != 0) for (int x = 0; x < SIDE * 3; x++) o[x] += k * p[x];
    }
  }
  ok = 1;
end:
  free(wx); free(wy); free(rows);
  return ok;
}

#ifndef TWU_NO_PYTHON
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_engine", "The C side of thiswayup.", -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__engine(void) { return PyModule_Create(&module); }
#endif
