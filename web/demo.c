/* The browser version: the package's own engine, plus a place to put things. */
#define TWU_NO_PYTHON
#include "../src/thiswayup/_engine.c"

static uint8_t bytes[2 * NUMBERS], square[512 * 512 * 4];
static float view[ROOM_R], room[ROOM_A + 2 * ROOM_B + ROOM_P + 2 * ROOM_R], scores[4 * BINS];
static Net *net;

API uint8_t *bytes_at(void) { return bytes; }
API int bytes_size(void) { return sizeof bytes; }
API int start(void) { return (net = net_new(bytes, sizeof bytes, 1)) != NULL; }
API uint8_t *square_at(void) { return square; }
API float *view_at(void) { return view; }
API float *scores_at(void) { return scores; }
/* Looks at part of a square picture (RGBA, side x side) and leaves 120 scores. */
API int look(int side, double x, double y, double size) {
  double box[4] = {x, y, size, size};
  if (!net_view(square, side, side, 4, 0, box, view)) return 0;
  net_run(net, view, room, scores);
  return 1;
}
