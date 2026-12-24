// Q6_K -> Q8_0 shared-expert upcast, checked against the independent reference dequantizer.
#include "ref/dequant.hpp"
#include "../src/model/ds41.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace ref;
int main() {
  const size_t n = 256 * 400;
  std::mt19937 r(7);
  std::vector<uint8_t> a(n / 256 * 210), b(n / 32 * 34);
  for (auto& x : a) x = (uint8_t)r();
  for (size_t i = 0; i < n / 256; i++) { __fp16 d = (__fp16)(0.0001f * (1 + r() % 50)); memcpy(&a[i * 210 + 208], &d, 2); }
  std::vector<float> x(n), y(n);
  ms::ds41::upcast_q6k_to_q8_0(a.data(), b.data(), n);
  dequant_row(QType::Q6_K, a.data(), x.data(), n);
  dequant_row(QType::Q8_0, b.data(), y.data(), n);
  double se = 0, sx = 0, worst = 0;
  for (size_t k = 0; k < n; k += 32) {
    float m = 0; for (int i = 0; i < 32; i++) m = std::max(m, std::fabs(x[k + i]));
    for (int i = 0; i < 32; i++) { double e = std::fabs(x[k+i] - y[k+i]); se += e*e; sx += (double)x[k+i]*x[k+i]; if (m > 0) worst = std::max(worst, e / (m / 127.0)); }
  }
  printf("relative rms error %.5f, worst error %.3f of one Q8_0 step\n", std::sqrt(se / sx), worst);
  return (worst < 0.6 && std::sqrt(se / sx) < 0.01) ? 0 : 1;
}
