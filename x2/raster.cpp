// Project anisotropic Gaussians in camera space, then alpha-composite by depth.
// Inputs are world-space centers, unit wxyz rotations, standard deviations,
// opacity and zero-order SH. The pose matrix is camera-to-world, row major.
#include <algorithm>
#include <cmath>
#include <vector>
struct Splat {
  float x, y, z, a, b, c, alpha, r, g, blue;
  int left, right, top, bottom, id;
};
extern "C" void raster(int count, const float *xyz, const float *rot,
                       const float *scale, const float *alpha, const float *sh,
                       const float *pose, const float *K, int width, int height,
                       float *out, float *median, int *ids,
                       const float *features, float *blend, int channels) {
  std::vector<Splat> visible;
  const float fx = K[0], fy = K[4], cx = K[2], cy = K[5];
  for (int i = 0; i < count; i++) {
    float p[3] = {};
    for (int j = 0; j < 3; j++)
      for (int k = 0; k < 3; k++)
        p[j] += pose[k * 4 + j] * (xyz[i * 3 + k] - pose[k * 4 + 3]);
    if (p[2] < 0.02f || alpha[i] < .0039f)
      continue;
    const float u = p[0] / p[2], v = p[1] / p[2];
    if (std::abs(u) > 2 || std::abs(v) > 2)
      continue;
    const float *q = rot + i * 4;
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float R[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
                        2 * (x * z + w * y),     2 * (x * y + w * z),
                        1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y),     2 * (y * z + w * x),
                        1 - 2 * (x * x + y * y)};
    float A = .3f, B = 0, C = .3f;
    for (int j = 0; j < 3; j++) {
      float dx = 0, dy = 0;
      for (int k = 0; k < 3; k++) {
        dx += (pose[k * 4] - u * pose[k * 4 + 2]) * R[k * 3 + j];
        dy += (pose[k * 4 + 1] - v * pose[k * 4 + 2]) * R[k * 3 + j];
      }
      dx *= fx * scale[i * 3 + j] / p[2];
      dy *= fy * scale[i * 3 + j] / p[2];
      A += dx * dx;
      B += dx * dy;
      C += dy * dy;
    }
    float det = A * C - B * B;
    if (!(det > 0))
      continue;
    float mx = u * fx + cx, my = v * fy + cy;
    int left = std::max(0, int(std::floor(mx - 3 * std::sqrt(A))));
    int right = std::min(width, int(std::ceil(mx + 3 * std::sqrt(A))));
    int top = std::max(0, int(std::floor(my - 3 * std::sqrt(C))));
    int bottom = std::min(height, int(std::ceil(my + 3 * std::sqrt(C))));
    if (left >= right || top >= bottom)
      continue;
    auto color = [&](int j) {
      return std::clamp(.5f + .28209479f * sh[3 * i + j], 0.f, 1.f);
    };
    visible.push_back({mx, my, p[2], C / det, -B / det, A / det, alpha[i],
                       color(0), color(1), color(2), left, right, top, bottom,
                       i});
  }
  std::sort(visible.begin(), visible.end(),
            [](auto &a, auto &b) { return a.z < b.z; });
  for (auto &s : visible) {
    for (int row = s.top; row < s.bottom; row++)
      for (int col = s.left; col < s.right; col++) {
        int pixel = row * width + col;
        auto ptr = out + 5 * pixel;
        if (ptr[4] > .9999f)
          continue;
        float dx = col + .5f - s.x, dy = row + .5f - s.y;
        float e = s.a * dx * dx + 2 * s.b * dx * dy + s.c * dy * dy;
        if (e > 9)
          continue;
        float opacity = std::min(.999f, s.alpha * std::exp(-.5f * e));
        if (opacity < 1.f / 255)
          continue;
        float weight = (1 - ptr[4]) * opacity;
        if (ids && ptr[4] < .5f && ptr[4] + weight >= .5f) {
          ids[pixel] = s.id;
          median[pixel] = s.z;
        }
        for (int j = 0; j < channels; j++)
          blend[pixel * channels + j] += weight * features[s.id * channels + j];
        ptr[0] += weight * s.r;
        ptr[1] += weight * s.g;
        ptr[2] += weight * s.blue;
        ptr[3] += weight * s.z;
        ptr[4] += weight;
      }
  }
  for (int i = 0; i < width * height; i++)
    if (out[i * 5 + 4] > 0)
      out[i * 5 + 3] /= out[i * 5 + 4];
}
