#ifdef ZNEDI3_ARM

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <arm_neon.h>
#include "alloc.h"
#include "ccdep.h"
#include "kernel.h"
#include "kernel_arm.h"
#include "kernel_common.h"

namespace znedi3 {
namespace {

inline FORCE_INLINE float32x4_t neon_rcp24_f32(float32x4_t x)
{
	float32x4_t r = vrecpeq_f32(x);
	r = vmulq_f32(r, vrecpsq_f32(x, r));
	r = vmulq_f32(r, vrecpsq_f32(x, r));
	return r;
}

inline FORCE_INLINE float32x4_t neon_rsqrt24_f32(float32x4_t x)
{
	float32x4_t r = vrsqrteq_f32(x);
	r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
	r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
	return r;
}

inline FORCE_INLINE float32x4_t neon_expf_f32(float32x4_t x)
{
	x = vfmaq_f32(vdupq_n_f32(EXPF_ONE_SCALED), x, vdupq_n_f32(EXPF_LN2_INV_SCALED));
	int32x4_t xi = vcvtq_s32_f32(x);

	// Clear the mantissa. This represents exp2(floor(x)).
	float32x4_t i = vreinterpretq_f32_s32(vandq_s32(xi, vdupq_n_s32(0x7F800000L)));
	// Reset the exponent to zero. This represents exp2(x - floor(x)).
	float32x4_t f = vreinterpretq_f32_s32(vorrq_s32(vandq_s32(xi, vdupq_n_s32(0x007FFFFFL)), vdupq_n_s32(0x3F800000L)));

	x = vdupq_n_f32(EXP2F_X_PLUS1_REMEZ[4]);
	x = vfmaq_f32(vdupq_n_f32(EXP2F_X_PLUS1_REMEZ[3]), f, x);
	x = vfmaq_f32(vdupq_n_f32(EXP2F_X_PLUS1_REMEZ[2]), f, x);
	x = vfmaq_f32(vdupq_n_f32(EXP2F_X_PLUS1_REMEZ[1]), f, x);
	x = vfmaq_f32(vdupq_n_f32(EXP2F_X_PLUS1_REMEZ[0]), f, x);

	return vmulq_f32(i, x);
}

inline FORCE_INLINE float32x4_t neon_elliott_f32(float32x4_t x)
{
	float32x4_t den = vaddq_f32(vabsq_f32(x), vdupq_n_f32(1.0f));
	return vmulq_f32(x, neon_rcp24_f32(den));
}

inline FORCE_INLINE float32x4_t neon_softmax_exp_f32(float32x4_t x)
{
	const uint32x4_t abs_mask = vdupq_n_u32(UINT32_MAX >> 1);

	uint32x4_t xbits = vreinterpretq_u32_f32(x);
	float32x4_t xabs = vreinterpretq_f32_u32(vandq_u32(xbits, abs_mask));
	uint32x4_t xsign = vbicq_u32(xbits, abs_mask);

	x = vminq_f32(xabs, vdupq_n_f32(80.0f));
	x = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(x), xsign));
	return neon_expf_f32(x);
}


inline FORCE_INLINE void gather_pixels_neon(const float * const *src, ptrdiff_t offset_x, ptrdiff_t xdim, ptrdiff_t ydim, float *buf, float64x2_t *partial_sum_sumsq)
{
	float64x2_t sum0 = vdupq_n_f64(0.0);
	float64x2_t sum1 = vdupq_n_f64(0.0);
	float64x2_t sumsq0 = vdupq_n_f64(0.0);
	float64x2_t sumsq1 = vdupq_n_f64(0.0);

	for (ptrdiff_t i = 0; i < ydim; ++i) {
		const float *srcp = src[i] + offset_x;

		for (ptrdiff_t j = 0; j < xdim; j += 4) {
			float32x4_t val = vld1q_f32(srcp + j);

			float64x2_t vald0 = vcvt_f64_f32(vget_low_f32(val));
			float64x2_t vald1 = vcvt_high_f64_f32(val);

			sum0 = vaddq_f64(sum0, vald0);
			sum1 = vaddq_f64(sum1, vald1);

			sumsq0 = vfmaq_f64(sumsq0, vald0, vald0);
			sumsq1 = vfmaq_f64(sumsq1, vald1, vald1);

			vst1q_f32(buf + i * xdim + j, val);
		}
	}

	partial_sum_sumsq[0] = vaddq_f64(sum0, sum1);
	partial_sum_sumsq[1] = vaddq_f64(sumsq0, sumsq1);
}

// The mstd rows are laid out at stride 8.
inline FORCE_INLINE void input_stddev_x4(const float64x2_t *partial_sum_sumsq, float *mstd, double inv_size)
{
	// Finish summing each pixel's partial sums.
	float64x2_t sum01 = vpaddq_f64(partial_sum_sumsq[0], partial_sum_sumsq[2]);
	float64x2_t sum23 = vpaddq_f64(partial_sum_sumsq[4], partial_sum_sumsq[6]);
	float64x2_t sumsq01 = vpaddq_f64(partial_sum_sumsq[1], partial_sum_sumsq[3]);
	float64x2_t sumsq23 = vpaddq_f64(partial_sum_sumsq[5], partial_sum_sumsq[7]);

	sum01 = vmulq_f64(sum01, vdupq_n_f64(inv_size));
	sum23 = vmulq_f64(sum23, vdupq_n_f64(inv_size));
	sumsq01 = vmulq_f64(sumsq01, vdupq_n_f64(inv_size));
	sumsq23 = vmulq_f64(sumsq23, vdupq_n_f64(inv_size));
	float64x2_t variance01 = vfmsq_f64(sumsq01, sum01, sum01);
	float64x2_t variance23 = vfmsq_f64(sumsq23, sum23, sum23);
	uint32x4_t epsilon_mask = vcombine_u32(vmovn_u64(vcgeq_f64(variance01, vdupq_n_f64(FLT_EPSILON))),
	                                       vmovn_u64(vcgeq_f64(variance23, vdupq_n_f64(FLT_EPSILON))));

	float32x4_t variance_f32 = vcvt_high_f32_f64(vcvt_f32_f64(variance01), variance23);
	float32x4_t stddev_inv = neon_rsqrt24_f32(variance_f32);
	float32x4_t stddev = vmulq_f32(stddev_inv, variance_f32);

	stddev_inv = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(stddev_inv), epsilon_mask));
	stddev = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(stddev), epsilon_mask));

	float32x4_t mstd0 = vcvt_high_f32_f64(vcvt_f32_f64(sum01), sum23);
	float32x4_t mstd1 = stddev;
	float32x4_t mstd2 = stddev_inv;
	float32x4_t mstd3 = vdupq_n_f32(0.0f);

	vst1q_f32(mstd + 0 * 8, mstd0);
	vst1q_f32(mstd + 1 * 8, mstd1);
	vst1q_f32(mstd + 2 * 8, mstd2);
	vst1q_f32(mstd + 3 * 8, mstd3);
}


inline FORCE_INLINE void prescreener_old_layer0_neon(const float kernel[4][48], const float bias[4], const float * const src[4], ptrdiff_t offset_x,
                                                     float *activation, ptrdiff_t activation_stride, unsigned n)
{
	ptrdiff_t activation_stride_f = activation_stride / sizeof(float);

	for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); i += 4) {
		vst1q_f32(activation + 0 * activation_stride_f + i, vdupq_n_f32(0.0f));
		vst1q_f32(activation + 1 * activation_stride_f + i, vdupq_n_f32(0.0f));
		vst1q_f32(activation + 2 * activation_stride_f + i, vdupq_n_f32(0.0f));
		vst1q_f32(activation + 3 * activation_stride_f + i, vdupq_n_f32(0.0f));
	}

	// Compute 48x4 convolution.
	for (ptrdiff_t k = 0; k < 4; ++k) {
		const float *window_p = src[k] + offset_x;

		// Coefficients for the 12 taps in this row, used by lane.
		const float32x4_t n0_c[3] = { vld1q_f32(&kernel[0][12 * k + 0]), vld1q_f32(&kernel[0][12 * k + 4]), vld1q_f32(&kernel[0][12 * k + 8]) };
		const float32x4_t n1_c[3] = { vld1q_f32(&kernel[1][12 * k + 0]), vld1q_f32(&kernel[1][12 * k + 4]), vld1q_f32(&kernel[1][12 * k + 8]) };
		const float32x4_t n2_c[3] = { vld1q_f32(&kernel[2][12 * k + 0]), vld1q_f32(&kernel[2][12 * k + 4]), vld1q_f32(&kernel[2][12 * k + 8]) };
		const float32x4_t n3_c[3] = { vld1q_f32(&kernel[3][12 * k + 0]), vld1q_f32(&kernel[3][12 * k + 4]), vld1q_f32(&kernel[3][12 * k + 8]) };

		for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); i += 8) {
			float32x4_t accum0a = vld1q_f32(activation + 0 * activation_stride_f + i + 0);
			float32x4_t accum0b = vld1q_f32(activation + 0 * activation_stride_f + i + 4);
			float32x4_t accum1a = vld1q_f32(activation + 1 * activation_stride_f + i + 0);
			float32x4_t accum1b = vld1q_f32(activation + 1 * activation_stride_f + i + 4);
			float32x4_t accum2a = vld1q_f32(activation + 2 * activation_stride_f + i + 0);
			float32x4_t accum2b = vld1q_f32(activation + 2 * activation_stride_f + i + 4);
			float32x4_t accum3a = vld1q_f32(activation + 3 * activation_stride_f + i + 0);
			float32x4_t accum3b = vld1q_f32(activation + 3 * activation_stride_f + i + 4);

			for (ptrdiff_t kk = 0; kk < 12; kk += 4) {
				float32x4_t x0a = vld1q_f32(window_p + i + kk + 0);
				float32x4_t x0b = vld1q_f32(window_p + i + kk + 4);
				float32x4_t x1a = vld1q_f32(window_p + i + kk + 1);
				float32x4_t x1b = vld1q_f32(window_p + i + kk + 5);
				float32x4_t x2a = vld1q_f32(window_p + i + kk + 2);
				float32x4_t x2b = vld1q_f32(window_p + i + kk + 6);
				float32x4_t x3a = vld1q_f32(window_p + i + kk + 3);
				float32x4_t x3b = vld1q_f32(window_p + i + kk + 7);

				accum0a = vfmaq_laneq_f32(accum0a, x0a, n0_c[kk / 4], 0);
				accum0b = vfmaq_laneq_f32(accum0b, x0b, n0_c[kk / 4], 0);
				accum1a = vfmaq_laneq_f32(accum1a, x0a, n1_c[kk / 4], 0);
				accum1b = vfmaq_laneq_f32(accum1b, x0b, n1_c[kk / 4], 0);
				accum2a = vfmaq_laneq_f32(accum2a, x0a, n2_c[kk / 4], 0);
				accum2b = vfmaq_laneq_f32(accum2b, x0b, n2_c[kk / 4], 0);
				accum3a = vfmaq_laneq_f32(accum3a, x0a, n3_c[kk / 4], 0);
				accum3b = vfmaq_laneq_f32(accum3b, x0b, n3_c[kk / 4], 0);

				accum0a = vfmaq_laneq_f32(accum0a, x1a, n0_c[kk / 4], 1);
				accum0b = vfmaq_laneq_f32(accum0b, x1b, n0_c[kk / 4], 1);
				accum1a = vfmaq_laneq_f32(accum1a, x1a, n1_c[kk / 4], 1);
				accum1b = vfmaq_laneq_f32(accum1b, x1b, n1_c[kk / 4], 1);
				accum2a = vfmaq_laneq_f32(accum2a, x1a, n2_c[kk / 4], 1);
				accum2b = vfmaq_laneq_f32(accum2b, x1b, n2_c[kk / 4], 1);
				accum3a = vfmaq_laneq_f32(accum3a, x1a, n3_c[kk / 4], 1);
				accum3b = vfmaq_laneq_f32(accum3b, x1b, n3_c[kk / 4], 1);

				accum0a = vfmaq_laneq_f32(accum0a, x2a, n0_c[kk / 4], 2);
				accum0b = vfmaq_laneq_f32(accum0b, x2b, n0_c[kk / 4], 2);
				accum1a = vfmaq_laneq_f32(accum1a, x2a, n1_c[kk / 4], 2);
				accum1b = vfmaq_laneq_f32(accum1b, x2b, n1_c[kk / 4], 2);
				accum2a = vfmaq_laneq_f32(accum2a, x2a, n2_c[kk / 4], 2);
				accum2b = vfmaq_laneq_f32(accum2b, x2b, n2_c[kk / 4], 2);
				accum3a = vfmaq_laneq_f32(accum3a, x2a, n3_c[kk / 4], 2);
				accum3b = vfmaq_laneq_f32(accum3b, x2b, n3_c[kk / 4], 2);

				accum0a = vfmaq_laneq_f32(accum0a, x3a, n0_c[kk / 4], 3);
				accum0b = vfmaq_laneq_f32(accum0b, x3b, n0_c[kk / 4], 3);
				accum1a = vfmaq_laneq_f32(accum1a, x3a, n1_c[kk / 4], 3);
				accum1b = vfmaq_laneq_f32(accum1b, x3b, n1_c[kk / 4], 3);
				accum2a = vfmaq_laneq_f32(accum2a, x3a, n2_c[kk / 4], 3);
				accum2b = vfmaq_laneq_f32(accum2b, x3b, n2_c[kk / 4], 3);
				accum3a = vfmaq_laneq_f32(accum3a, x3a, n3_c[kk / 4], 3);
				accum3b = vfmaq_laneq_f32(accum3b, x3b, n3_c[kk / 4], 3);
			}

			vst1q_f32(activation + 0 * activation_stride_f + i + 0, accum0a);
			vst1q_f32(activation + 0 * activation_stride_f + i + 4, accum0b);
			vst1q_f32(activation + 1 * activation_stride_f + i + 0, accum1a);
			vst1q_f32(activation + 1 * activation_stride_f + i + 4, accum1b);
			vst1q_f32(activation + 2 * activation_stride_f + i + 0, accum2a);
			vst1q_f32(activation + 2 * activation_stride_f + i + 4, accum2b);
			vst1q_f32(activation + 3 * activation_stride_f + i + 0, accum3a);
			vst1q_f32(activation + 3 * activation_stride_f + i + 4, accum3b);
		}
	}

	// Add bias and apply elliott function.
	const float32x4_t bias0 = vdupq_n_f32(bias[0]);
	const float32x4_t bias1 = vdupq_n_f32(bias[1]);
	const float32x4_t bias2 = vdupq_n_f32(bias[2]);
	const float32x4_t bias3 = vdupq_n_f32(bias[3]);

	for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); i += 4) {
		float32x4_t n0 = vld1q_f32(activation + 0 * activation_stride_f + i);
		float32x4_t n1 = vld1q_f32(activation + 1 * activation_stride_f + i);
		float32x4_t n2 = vld1q_f32(activation + 2 * activation_stride_f + i);
		float32x4_t n3 = vld1q_f32(activation + 3 * activation_stride_f + i);

		n0 = vaddq_f32(n0, bias0);
		n1 = vaddq_f32(n1, bias1);
		n2 = vaddq_f32(n2, bias2);
		n3 = vaddq_f32(n3, bias3);

		n1 = neon_elliott_f32(n1);
		n2 = neon_elliott_f32(n2);
		n3 = neon_elliott_f32(n3);

		vst1q_f32(activation + 0 * activation_stride_f + i, n0);
		vst1q_f32(activation + 1 * activation_stride_f + i, n1);
		vst1q_f32(activation + 2 * activation_stride_f + i, n2);
		vst1q_f32(activation + 3 * activation_stride_f + i, n3);
	}
}

inline FORCE_INLINE void prescreener_old_layer1_neon(const float kernel[4][4], const float bias[4], float *activation, ptrdiff_t activation_stride, unsigned n)
{
	const ptrdiff_t activation_stride_f = activation_stride / sizeof(float);

	const float32x4_t n0_c = vld1q_f32(kernel[0]);
	const float32x4_t n1_c = vld1q_f32(kernel[1]);
	const float32x4_t n2_c = vld1q_f32(kernel[2]);
	const float32x4_t n3_c = vld1q_f32(kernel[3]);

	const float32x4_t bias0 = vdupq_n_f32(bias[0]);
	const float32x4_t bias1 = vdupq_n_f32(bias[1]);
	const float32x4_t bias2 = vdupq_n_f32(bias[2]);
	const float32x4_t bias3 = vdupq_n_f32(bias[3]);

	// Compute 4x4 convolution.
	for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); i += 4) {
		float32x4_t x0 = vld1q_f32(activation + 0 * activation_stride_f + i);
		float32x4_t x1 = vld1q_f32(activation + 1 * activation_stride_f + i);
		float32x4_t x2 = vld1q_f32(activation + 2 * activation_stride_f + i);
		float32x4_t x3 = vld1q_f32(activation + 3 * activation_stride_f + i);

		float32x4_t accum0 = vfmaq_laneq_f32(bias0, x0, n0_c, 0);
		float32x4_t accum1 = vfmaq_laneq_f32(bias1, x0, n1_c, 0);
		float32x4_t accum2 = vfmaq_laneq_f32(bias2, x0, n2_c, 0);
		float32x4_t accum3 = vfmaq_laneq_f32(bias3, x0, n3_c, 0);

		accum0 = vfmaq_laneq_f32(accum0, x1, n0_c, 1);
		accum1 = vfmaq_laneq_f32(accum1, x1, n1_c, 1);
		accum2 = vfmaq_laneq_f32(accum2, x1, n2_c, 1);
		accum3 = vfmaq_laneq_f32(accum3, x1, n3_c, 1);

		accum0 = vfmaq_laneq_f32(accum0, x2, n0_c, 2);
		accum1 = vfmaq_laneq_f32(accum1, x2, n1_c, 2);
		accum2 = vfmaq_laneq_f32(accum2, x2, n2_c, 2);
		accum3 = vfmaq_laneq_f32(accum3, x2, n3_c, 2);

		accum0 = vfmaq_laneq_f32(accum0, x3, n0_c, 3);
		accum1 = vfmaq_laneq_f32(accum1, x3, n1_c, 3);
		accum2 = vfmaq_laneq_f32(accum2, x3, n2_c, 3);
		accum3 = vfmaq_laneq_f32(accum3, x3, n3_c, 3);

		vst1q_f32(activation + 4 * activation_stride_f + i, neon_elliott_f32(accum0));
		vst1q_f32(activation + 5 * activation_stride_f + i, neon_elliott_f32(accum1));
		vst1q_f32(activation + 6 * activation_stride_f + i, neon_elliott_f32(accum2));
		vst1q_f32(activation + 7 * activation_stride_f + i, neon_elliott_f32(accum3));
	}
}

inline FORCE_INLINE void prescreener_old_layer2_neon(const float kernel[4][8], const float bias[4], float *activation, ptrdiff_t activation_stride,
                                                     unsigned char *prescreen, unsigned n)
{
	const ptrdiff_t activation_stride_f = activation_stride / sizeof(float);

	const float32x4_t n0_c0 = vld1q_f32(kernel[0] + 0);
	const float32x4_t n0_c1 = vld1q_f32(kernel[0] + 4);
	const float32x4_t n1_c0 = vld1q_f32(kernel[1] + 0);
	const float32x4_t n1_c1 = vld1q_f32(kernel[1] + 4);
	const float32x4_t n2_c0 = vld1q_f32(kernel[2] + 0);
	const float32x4_t n2_c1 = vld1q_f32(kernel[2] + 4);
	const float32x4_t n3_c0 = vld1q_f32(kernel[3] + 0);
	const float32x4_t n3_c1 = vld1q_f32(kernel[3] + 4);

	const float32x4_t bias0 = vdupq_n_f32(bias[0]);
	const float32x4_t bias1 = vdupq_n_f32(bias[1]);
	const float32x4_t bias2 = vdupq_n_f32(bias[2]);
	const float32x4_t bias3 = vdupq_n_f32(bias[3]);

	// Compute 4x8 convolution and collapse neurons.
	for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); i += 4) {
		float32x4_t x0 = vld1q_f32(activation + 0 * activation_stride_f + i);
		float32x4_t x1 = vld1q_f32(activation + 1 * activation_stride_f + i);
		float32x4_t x2 = vld1q_f32(activation + 2 * activation_stride_f + i);
		float32x4_t x3 = vld1q_f32(activation + 3 * activation_stride_f + i);
		float32x4_t x4 = vld1q_f32(activation + 4 * activation_stride_f + i);
		float32x4_t x5 = vld1q_f32(activation + 5 * activation_stride_f + i);
		float32x4_t x6 = vld1q_f32(activation + 6 * activation_stride_f + i);
		float32x4_t x7 = vld1q_f32(activation + 7 * activation_stride_f + i);
		float32x4_t accum0a, accum0b, accum1a, accum1b, accum2a, accum2b, accum3a, accum3b;

		accum0a = vfmaq_laneq_f32(bias0, x0, n0_c0, 0);
		accum1a = vfmaq_laneq_f32(bias1, x0, n1_c0, 0);
		accum2a = vfmaq_laneq_f32(bias2, x0, n2_c0, 0);
		accum3a = vfmaq_laneq_f32(bias3, x0, n3_c0, 0);

		accum0b = vmulq_laneq_f32(x1, n0_c0, 1);
		accum1b = vmulq_laneq_f32(x1, n1_c0, 1);
		accum2b = vmulq_laneq_f32(x1, n2_c0, 1);
		accum3b = vmulq_laneq_f32(x1, n3_c0, 1);

		accum0a = vfmaq_laneq_f32(accum0a, x2, n0_c0, 2);
		accum1a = vfmaq_laneq_f32(accum1a, x2, n1_c0, 2);
		accum2a = vfmaq_laneq_f32(accum2a, x2, n2_c0, 2);
		accum3a = vfmaq_laneq_f32(accum3a, x2, n3_c0, 2);

		accum0b = vfmaq_laneq_f32(accum0b, x3, n0_c0, 3);
		accum1b = vfmaq_laneq_f32(accum1b, x3, n1_c0, 3);
		accum2b = vfmaq_laneq_f32(accum2b, x3, n2_c0, 3);
		accum3b = vfmaq_laneq_f32(accum3b, x3, n3_c0, 3);

		accum0a = vfmaq_laneq_f32(accum0a, x4, n0_c1, 0);
		accum1a = vfmaq_laneq_f32(accum1a, x4, n1_c1, 0);
		accum2a = vfmaq_laneq_f32(accum2a, x4, n2_c1, 0);
		accum3a = vfmaq_laneq_f32(accum3a, x4, n3_c1, 0);

		accum0b = vfmaq_laneq_f32(accum0b, x5, n0_c1, 1);
		accum1b = vfmaq_laneq_f32(accum1b, x5, n1_c1, 1);
		accum2b = vfmaq_laneq_f32(accum2b, x5, n2_c1, 1);
		accum3b = vfmaq_laneq_f32(accum3b, x5, n3_c1, 1);

		accum0a = vfmaq_laneq_f32(accum0a, x6, n0_c1, 2);
		accum1a = vfmaq_laneq_f32(accum1a, x6, n1_c1, 2);
		accum2a = vfmaq_laneq_f32(accum2a, x6, n2_c1, 2);
		accum3a = vfmaq_laneq_f32(accum3a, x6, n3_c1, 2);

		accum0b = vfmaq_laneq_f32(accum0b, x7, n0_c1, 3);
		accum1b = vfmaq_laneq_f32(accum1b, x7, n1_c1, 3);
		accum2b = vfmaq_laneq_f32(accum2b, x7, n2_c1, 3);
		accum3b = vfmaq_laneq_f32(accum3b, x7, n3_c1, 3);

		float32x4_t activation8 = vaddq_f32(accum0a, accum0b);
		float32x4_t activation9 = vaddq_f32(accum1a, accum1b);
		float32x4_t activation10 = vaddq_f32(accum2a, accum2b);
		float32x4_t activation11 = vaddq_f32(accum3a, accum3b);

		activation8 = vmaxq_f32(activation8, activation9);
		activation10 = vmaxq_f32(activation10, activation11);

		uint32x4_t mask = vcleq_f32(activation10, activation8);
		uint16x4_t mask16 = vmovn_u32(mask);
		uint8x8_t mask8 = vmovn_u16(vcombine_u16(mask16, mask16));
		vst1_lane_u32(reinterpret_cast<uint32_t *>(prescreen + i), vreinterpret_u32_u8(mask8), 0);
	}
}


class PrescreenerOldNEON final : public Prescreener {
	PrescreenerOldCoefficients m_data;
public:
	PrescreenerOldNEON(const PrescreenerOldCoefficients &data, double half) :
		m_data(data)
	{
		subtract_mean(m_data, half);
	}

	size_t get_tmp_size() const noexcept override
	{
		return 8 * 512 * sizeof(float);
	}

	void process(const float * const src[4], unsigned char *prescreen, void *tmp, unsigned n) const noexcept override
	{
		float *activation = static_cast<float *>(tmp);
		ptrdiff_t activation_stride = 512 * sizeof(float);

		ptrdiff_t window_offset = 5;

		for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); i += 512) {
			unsigned nn = static_cast<unsigned>(i + 512 > static_cast<ptrdiff_t>(n) ? static_cast<ptrdiff_t>(n) - i : 512);

			prescreener_old_layer0_neon(m_data.kernel_l0, m_data.bias_l0, src, i - window_offset, activation, activation_stride, nn);
			prescreener_old_layer1_neon(m_data.kernel_l1, m_data.bias_l1, activation, activation_stride, nn);
			prescreener_old_layer2_neon(m_data.kernel_l2, m_data.bias_l2, activation, activation_stride, prescreen + i, nn);
		}
	}
};


class PrescreenerNewNEON final : public Prescreener {
	PrescreenerNewCoefficients m_data;
public:
	PrescreenerNewNEON(const PrescreenerNewCoefficients &data, double half) :
		m_data(data)
	{
		subtract_mean(m_data, half);
	}

	size_t get_tmp_size() const noexcept override { return 0; }

	void process(const float * const src[4], unsigned char *prescreen, void *, unsigned n) const noexcept override
	{
		const PrescreenerNewCoefficients &data = m_data;
		ptrdiff_t window_offset = 6;

		const float32x4_t bias_l0 = vld1q_f32(data.bias_l0);
		const float32x4_t n0_l1 = vld1q_f32(data.kernel_l1[0]);
		const float32x4_t n1_l1 = vld1q_f32(data.kernel_l1[1]);
		const float32x4_t n2_l1 = vld1q_f32(data.kernel_l1[2]);
		const float32x4_t n3_l1 = vld1q_f32(data.kernel_l1[3]);
		const float32x4_t bias_l1 = vld1q_f32(data.bias_l1);

		for (ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(n); j += 8) {
			// Layer 1. Pixels [0-3] are accumulated in the "a" registers and
			// pixels [4-7] in the "b" registers. Taps [0-7] and [8-15] of each
			// row are accumulated separately.
			float32x4_t n0a_lo = vdupq_n_f32(0.0f), n0a_hi = vdupq_n_f32(0.0f), n0b_lo = vdupq_n_f32(0.0f), n0b_hi = vdupq_n_f32(0.0f);
			float32x4_t n1a_lo = vdupq_n_f32(0.0f), n1a_hi = vdupq_n_f32(0.0f), n1b_lo = vdupq_n_f32(0.0f), n1b_hi = vdupq_n_f32(0.0f);
			float32x4_t n2a_lo = vdupq_n_f32(0.0f), n2a_hi = vdupq_n_f32(0.0f), n2b_lo = vdupq_n_f32(0.0f), n2b_hi = vdupq_n_f32(0.0f);
			float32x4_t n3a_lo = vdupq_n_f32(0.0f), n3a_hi = vdupq_n_f32(0.0f), n3b_lo = vdupq_n_f32(0.0f), n3b_hi = vdupq_n_f32(0.0f);

			for (ptrdiff_t k = 0; k < 4; ++k) {
				const float *srcp = src[k] - window_offset + j;

				// The window for pixels [4-7] starts 4 taps after the window
				// for pixels [0-3], so 5 loads cover both.
				float32x4_t x0 = vld1q_f32(srcp + 0);
				float32x4_t x1 = vld1q_f32(srcp + 4);
				float32x4_t x2 = vld1q_f32(srcp + 8);
				float32x4_t x3 = vld1q_f32(srcp + 12);
				float32x4_t x4 = vld1q_f32(srcp + 16);
				float32x4_t c0, c1, c2, c3;

				c0 = vld1q_f32(data.kernel_l0[0] + 16 * k + 0);
				c1 = vld1q_f32(data.kernel_l0[0] + 16 * k + 4);
				c2 = vld1q_f32(data.kernel_l0[0] + 16 * k + 8);
				c3 = vld1q_f32(data.kernel_l0[0] + 16 * k + 12);
				n0a_lo = vfmaq_f32(vfmaq_f32(n0a_lo, c0, x0), c1, x1);
				n0a_hi = vfmaq_f32(vfmaq_f32(n0a_hi, c2, x2), c3, x3);
				n0b_lo = vfmaq_f32(vfmaq_f32(n0b_lo, c0, x1), c1, x2);
				n0b_hi = vfmaq_f32(vfmaq_f32(n0b_hi, c2, x3), c3, x4);

				c0 = vld1q_f32(data.kernel_l0[1] + 16 * k + 0);
				c1 = vld1q_f32(data.kernel_l0[1] + 16 * k + 4);
				c2 = vld1q_f32(data.kernel_l0[1] + 16 * k + 8);
				c3 = vld1q_f32(data.kernel_l0[1] + 16 * k + 12);
				n1a_lo = vfmaq_f32(vfmaq_f32(n1a_lo, c0, x0), c1, x1);
				n1a_hi = vfmaq_f32(vfmaq_f32(n1a_hi, c2, x2), c3, x3);
				n1b_lo = vfmaq_f32(vfmaq_f32(n1b_lo, c0, x1), c1, x2);
				n1b_hi = vfmaq_f32(vfmaq_f32(n1b_hi, c2, x3), c3, x4);

				c0 = vld1q_f32(data.kernel_l0[2] + 16 * k + 0);
				c1 = vld1q_f32(data.kernel_l0[2] + 16 * k + 4);
				c2 = vld1q_f32(data.kernel_l0[2] + 16 * k + 8);
				c3 = vld1q_f32(data.kernel_l0[2] + 16 * k + 12);
				n2a_lo = vfmaq_f32(vfmaq_f32(n2a_lo, c0, x0), c1, x1);
				n2a_hi = vfmaq_f32(vfmaq_f32(n2a_hi, c2, x2), c3, x3);
				n2b_lo = vfmaq_f32(vfmaq_f32(n2b_lo, c0, x1), c1, x2);
				n2b_hi = vfmaq_f32(vfmaq_f32(n2b_hi, c2, x3), c3, x4);

				c0 = vld1q_f32(data.kernel_l0[3] + 16 * k + 0);
				c1 = vld1q_f32(data.kernel_l0[3] + 16 * k + 4);
				c2 = vld1q_f32(data.kernel_l0[3] + 16 * k + 8);
				c3 = vld1q_f32(data.kernel_l0[3] + 16 * k + 12);
				n3a_lo = vfmaq_f32(vfmaq_f32(n3a_lo, c0, x0), c1, x1);
				n3a_hi = vfmaq_f32(vfmaq_f32(n3a_hi, c2, x2), c3, x3);
				n3b_lo = vfmaq_f32(vfmaq_f32(n3b_lo, c0, x1), c1, x2);
				n3b_hi = vfmaq_f32(vfmaq_f32(n3b_hi, c2, x3), c3, x4);
			}

			// Finish summing neurons. Each output lane holds one neuron.
			float32x4_t activation_l0a = vpaddq_f32(vpaddq_f32(vaddq_f32(n0a_lo, n0a_hi), vaddq_f32(n1a_lo, n1a_hi)),
			                                        vpaddq_f32(vaddq_f32(n2a_lo, n2a_hi), vaddq_f32(n3a_lo, n3a_hi)));
			float32x4_t activation_l0b = vpaddq_f32(vpaddq_f32(vaddq_f32(n0b_lo, n0b_hi), vaddq_f32(n1b_lo, n1b_hi)),
			                                        vpaddq_f32(vaddq_f32(n2b_lo, n2b_hi), vaddq_f32(n3b_lo, n3b_hi)));

			activation_l0a = neon_elliott_f32(vaddq_f32(activation_l0a, bias_l0));
			activation_l0b = neon_elliott_f32(vaddq_f32(activation_l0b, bias_l0));

			// Layer 2.
			float32x4_t activation_l1a = vpaddq_f32(vpaddq_f32(vmulq_f32(n0_l1, activation_l0a), vmulq_f32(n1_l1, activation_l0a)),
			                                        vpaddq_f32(vmulq_f32(n2_l1, activation_l0a), vmulq_f32(n3_l1, activation_l0a)));
			float32x4_t activation_l1b = vpaddq_f32(vpaddq_f32(vmulq_f32(n0_l1, activation_l0b), vmulq_f32(n1_l1, activation_l0b)),
			                                        vpaddq_f32(vmulq_f32(n2_l1, activation_l0b), vmulq_f32(n3_l1, activation_l0b)));

			activation_l1a = vaddq_f32(activation_l1a, bias_l1);
			activation_l1b = vaddq_f32(activation_l1b, bias_l1);

			uint32x4_t mask_a = vcgtq_f32(activation_l1a, vdupq_n_f32(0.0f));
			uint32x4_t mask_b = vcgtq_f32(activation_l1b, vdupq_n_f32(0.0f));

			uint8x8_t prescreen_mask = vmovn_u16(vcombine_u16(vmovn_u32(mask_a), vmovn_u32(mask_b)));
			vst1_u8(prescreen + j, prescreen_mask);
		}
	}
};


inline FORCE_INLINE void softmax_exp(float *ptr, unsigned n)
{
	for (unsigned i = 0; i < n; i += 4) {
		vst1q_f32(ptr + i, neon_softmax_exp_f32(vld1q_f32(ptr + i)));
	}
}

// 8-row strips x 8 pixels, 4 columns per step. Each input vector holds 4
// consecutive inputs of one pixel, which are applied by lane.
inline FORCE_INLINE void sgemv_x8_neon(const float *matrix, const float *vector, const float *bias, unsigned matrix_rows, unsigned matrix_cols,
                                       float *result, unsigned nns, const float *scale)
{
	float *activation_softmax = result;
	float *activation_elliott = result + 8 * static_cast<ptrdiff_t>(nns);
	ptrdiff_t cols = matrix_cols;
	ptrdiff_t rows = matrix_rows;

	for (ptrdiff_t i = 0; i < rows; i += 8) {
		float32x4_t accum00 = vdupq_n_f32(0.0f), accum01 = vdupq_n_f32(0.0f);
		float32x4_t accum10 = vdupq_n_f32(0.0f), accum11 = vdupq_n_f32(0.0f);
		float32x4_t accum20 = vdupq_n_f32(0.0f), accum21 = vdupq_n_f32(0.0f);
		float32x4_t accum30 = vdupq_n_f32(0.0f), accum31 = vdupq_n_f32(0.0f);
		float32x4_t accum40 = vdupq_n_f32(0.0f), accum41 = vdupq_n_f32(0.0f);
		float32x4_t accum50 = vdupq_n_f32(0.0f), accum51 = vdupq_n_f32(0.0f);
		float32x4_t accum60 = vdupq_n_f32(0.0f), accum61 = vdupq_n_f32(0.0f);
		float32x4_t accum70 = vdupq_n_f32(0.0f), accum71 = vdupq_n_f32(0.0f);

		for (ptrdiff_t j = 0; j < cols; j += 4) {
			const float *col = matrix + j * rows + i;

			float32x4_t c00 = vld1q_f32(col + 0 * rows + 0), c01 = vld1q_f32(col + 0 * rows + 4);
			float32x4_t c10 = vld1q_f32(col + 1 * rows + 0), c11 = vld1q_f32(col + 1 * rows + 4);
			float32x4_t c20 = vld1q_f32(col + 2 * rows + 0), c21 = vld1q_f32(col + 2 * rows + 4);
			float32x4_t c30 = vld1q_f32(col + 3 * rows + 0), c31 = vld1q_f32(col + 3 * rows + 4);

			float32x4_t x;

			x = vld1q_f32(vector + 0 * cols + j);
			accum00 = vfmaq_laneq_f32(accum00, c00, x, 0);
			accum01 = vfmaq_laneq_f32(accum01, c01, x, 0);
			accum00 = vfmaq_laneq_f32(accum00, c10, x, 1);
			accum01 = vfmaq_laneq_f32(accum01, c11, x, 1);
			accum00 = vfmaq_laneq_f32(accum00, c20, x, 2);
			accum01 = vfmaq_laneq_f32(accum01, c21, x, 2);
			accum00 = vfmaq_laneq_f32(accum00, c30, x, 3);
			accum01 = vfmaq_laneq_f32(accum01, c31, x, 3);

			x = vld1q_f32(vector + 1 * cols + j);
			accum10 = vfmaq_laneq_f32(accum10, c00, x, 0);
			accum11 = vfmaq_laneq_f32(accum11, c01, x, 0);
			accum10 = vfmaq_laneq_f32(accum10, c10, x, 1);
			accum11 = vfmaq_laneq_f32(accum11, c11, x, 1);
			accum10 = vfmaq_laneq_f32(accum10, c20, x, 2);
			accum11 = vfmaq_laneq_f32(accum11, c21, x, 2);
			accum10 = vfmaq_laneq_f32(accum10, c30, x, 3);
			accum11 = vfmaq_laneq_f32(accum11, c31, x, 3);

			x = vld1q_f32(vector + 2 * cols + j);
			accum20 = vfmaq_laneq_f32(accum20, c00, x, 0);
			accum21 = vfmaq_laneq_f32(accum21, c01, x, 0);
			accum20 = vfmaq_laneq_f32(accum20, c10, x, 1);
			accum21 = vfmaq_laneq_f32(accum21, c11, x, 1);
			accum20 = vfmaq_laneq_f32(accum20, c20, x, 2);
			accum21 = vfmaq_laneq_f32(accum21, c21, x, 2);
			accum20 = vfmaq_laneq_f32(accum20, c30, x, 3);
			accum21 = vfmaq_laneq_f32(accum21, c31, x, 3);

			x = vld1q_f32(vector + 3 * cols + j);
			accum30 = vfmaq_laneq_f32(accum30, c00, x, 0);
			accum31 = vfmaq_laneq_f32(accum31, c01, x, 0);
			accum30 = vfmaq_laneq_f32(accum30, c10, x, 1);
			accum31 = vfmaq_laneq_f32(accum31, c11, x, 1);
			accum30 = vfmaq_laneq_f32(accum30, c20, x, 2);
			accum31 = vfmaq_laneq_f32(accum31, c21, x, 2);
			accum30 = vfmaq_laneq_f32(accum30, c30, x, 3);
			accum31 = vfmaq_laneq_f32(accum31, c31, x, 3);

			x = vld1q_f32(vector + 4 * cols + j);
			accum40 = vfmaq_laneq_f32(accum40, c00, x, 0);
			accum41 = vfmaq_laneq_f32(accum41, c01, x, 0);
			accum40 = vfmaq_laneq_f32(accum40, c10, x, 1);
			accum41 = vfmaq_laneq_f32(accum41, c11, x, 1);
			accum40 = vfmaq_laneq_f32(accum40, c20, x, 2);
			accum41 = vfmaq_laneq_f32(accum41, c21, x, 2);
			accum40 = vfmaq_laneq_f32(accum40, c30, x, 3);
			accum41 = vfmaq_laneq_f32(accum41, c31, x, 3);

			x = vld1q_f32(vector + 5 * cols + j);
			accum50 = vfmaq_laneq_f32(accum50, c00, x, 0);
			accum51 = vfmaq_laneq_f32(accum51, c01, x, 0);
			accum50 = vfmaq_laneq_f32(accum50, c10, x, 1);
			accum51 = vfmaq_laneq_f32(accum51, c11, x, 1);
			accum50 = vfmaq_laneq_f32(accum50, c20, x, 2);
			accum51 = vfmaq_laneq_f32(accum51, c21, x, 2);
			accum50 = vfmaq_laneq_f32(accum50, c30, x, 3);
			accum51 = vfmaq_laneq_f32(accum51, c31, x, 3);

			x = vld1q_f32(vector + 6 * cols + j);
			accum60 = vfmaq_laneq_f32(accum60, c00, x, 0);
			accum61 = vfmaq_laneq_f32(accum61, c01, x, 0);
			accum60 = vfmaq_laneq_f32(accum60, c10, x, 1);
			accum61 = vfmaq_laneq_f32(accum61, c11, x, 1);
			accum60 = vfmaq_laneq_f32(accum60, c20, x, 2);
			accum61 = vfmaq_laneq_f32(accum61, c21, x, 2);
			accum60 = vfmaq_laneq_f32(accum60, c30, x, 3);
			accum61 = vfmaq_laneq_f32(accum61, c31, x, 3);

			x = vld1q_f32(vector + 7 * cols + j);
			accum70 = vfmaq_laneq_f32(accum70, c00, x, 0);
			accum71 = vfmaq_laneq_f32(accum71, c01, x, 0);
			accum70 = vfmaq_laneq_f32(accum70, c10, x, 1);
			accum71 = vfmaq_laneq_f32(accum71, c11, x, 1);
			accum70 = vfmaq_laneq_f32(accum70, c20, x, 2);
			accum71 = vfmaq_laneq_f32(accum71, c21, x, 2);
			accum70 = vfmaq_laneq_f32(accum70, c30, x, 3);
			accum71 = vfmaq_laneq_f32(accum71, c31, x, 3);
		}
		float32x4_t bias0 = vld1q_f32(bias + i + 0);
		float32x4_t bias1 = vld1q_f32(bias + i + 4);

		// nns is a multiple of 16, so the strip never straddles the softmax
		// and elliott halves of the matrix.
		float *dst = i >= static_cast<ptrdiff_t>(nns) ? activation_elliott + (i - nns) : activation_softmax + i;

		vst1q_f32(dst + 0 * static_cast<ptrdiff_t>(nns) + 0, vfmaq_n_f32(bias0, accum00, scale[0]));
		vst1q_f32(dst + 0 * static_cast<ptrdiff_t>(nns) + 4, vfmaq_n_f32(bias1, accum01, scale[0]));

		vst1q_f32(dst + 1 * static_cast<ptrdiff_t>(nns) + 0, vfmaq_n_f32(bias0, accum10, scale[1]));
		vst1q_f32(dst + 1 * static_cast<ptrdiff_t>(nns) + 4, vfmaq_n_f32(bias1, accum11, scale[1]));

		vst1q_f32(dst + 2 * static_cast<ptrdiff_t>(nns) + 0, vfmaq_n_f32(bias0, accum20, scale[2]));
		vst1q_f32(dst + 2 * static_cast<ptrdiff_t>(nns) + 4, vfmaq_n_f32(bias1, accum21, scale[2]));

		vst1q_f32(dst + 3 * static_cast<ptrdiff_t>(nns) + 0, vfmaq_n_f32(bias0, accum30, scale[3]));
		vst1q_f32(dst + 3 * static_cast<ptrdiff_t>(nns) + 4, vfmaq_n_f32(bias1, accum31, scale[3]));

		vst1q_f32(dst + 4 * static_cast<ptrdiff_t>(nns) + 0, vfmaq_n_f32(bias0, accum40, scale[4]));
		vst1q_f32(dst + 4 * static_cast<ptrdiff_t>(nns) + 4, vfmaq_n_f32(bias1, accum41, scale[4]));

		vst1q_f32(dst + 5 * static_cast<ptrdiff_t>(nns) + 0, vfmaq_n_f32(bias0, accum50, scale[5]));
		vst1q_f32(dst + 5 * static_cast<ptrdiff_t>(nns) + 4, vfmaq_n_f32(bias1, accum51, scale[5]));

		vst1q_f32(dst + 6 * static_cast<ptrdiff_t>(nns) + 0, vfmaq_n_f32(bias0, accum60, scale[6]));
		vst1q_f32(dst + 6 * static_cast<ptrdiff_t>(nns) + 4, vfmaq_n_f32(bias1, accum61, scale[6]));

		vst1q_f32(dst + 7 * static_cast<ptrdiff_t>(nns) + 0, vfmaq_n_f32(bias0, accum70, scale[7]));
		vst1q_f32(dst + 7 * static_cast<ptrdiff_t>(nns) + 4, vfmaq_n_f32(bias1, accum71, scale[7]));
	}
}

// wae5 for 4 pixels. The mstd rows are laid out at stride 8.
inline FORCE_INLINE void wae5_x4(const float *softmax, const float *elliott, unsigned n, float *mstd)
{
	float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f), vsum2 = vdupq_n_f32(0.0f), vsum3 = vdupq_n_f32(0.0f);
	float32x4_t wsum0 = vdupq_n_f32(0.0f), wsum1 = vdupq_n_f32(0.0f), wsum2 = vdupq_n_f32(0.0f), wsum3 = vdupq_n_f32(0.0f);

	for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); i += 4) {
		float32x4_t s0 = vld1q_f32(softmax + 0 * static_cast<ptrdiff_t>(n) + i);
		float32x4_t s1 = vld1q_f32(softmax + 1 * static_cast<ptrdiff_t>(n) + i);
		float32x4_t s2 = vld1q_f32(softmax + 2 * static_cast<ptrdiff_t>(n) + i);
		float32x4_t s3 = vld1q_f32(softmax + 3 * static_cast<ptrdiff_t>(n) + i);

		float32x4_t e0 = neon_elliott_f32(vld1q_f32(elliott + 0 * static_cast<ptrdiff_t>(n) + i));
		float32x4_t e1 = neon_elliott_f32(vld1q_f32(elliott + 1 * static_cast<ptrdiff_t>(n) + i));
		float32x4_t e2 = neon_elliott_f32(vld1q_f32(elliott + 2 * static_cast<ptrdiff_t>(n) + i));
		float32x4_t e3 = neon_elliott_f32(vld1q_f32(elliott + 3 * static_cast<ptrdiff_t>(n) + i));

		vsum0 = vfmaq_f32(vsum0, s0, e0);
		vsum1 = vfmaq_f32(vsum1, s1, e1);
		vsum2 = vfmaq_f32(vsum2, s2, e2);
		vsum3 = vfmaq_f32(vsum3, s3, e3);

		wsum0 = vaddq_f32(wsum0, s0);
		wsum1 = vaddq_f32(wsum1, s1);
		wsum2 = vaddq_f32(wsum2, s2);
		wsum3 = vaddq_f32(wsum3, s3);
	}

	// Reduce to one lane per pixel.
	float32x4_t vsum = vpaddq_f32(vpaddq_f32(vsum0, vsum1), vpaddq_f32(vsum2, vsum3));
	float32x4_t wsum = vpaddq_f32(vpaddq_f32(wsum0, wsum1), vpaddq_f32(wsum2, wsum3));

	uint32x4_t mask = vcgtq_f32(wsum, vdupq_n_f32(1e-10f));

	float32x4_t mstd0 = vld1q_f32(mstd + 0 * 8);
	float32x4_t mstd1 = vld1q_f32(mstd + 1 * 8);
	float32x4_t mstd3 = vld1q_f32(mstd + 3 * 8);

	float32x4_t result = vmulq_n_f32(vsum, 5.0f);
	result = vdivq_f32(result, wsum);
	result = vfmaq_f32(mstd0, result, mstd1);
	result = vbslq_f32(mask, result, mstd0);

	vst1q_f32(mstd + 3 * 8, vaddq_f32(mstd3, result));
}


// The weight matrix is streamed once per 8 gathered pixels; the batch is
// flushed through the model whenever 8 non-prescreened pixels accumulate.
class PredictorNEON final : public Predictor {
	InterleavedPredictorModel m_model;
	double m_inv_filter_size;
	bool m_use_q2;

	void apply_model(const float *input, float *activation, float *mstd, const float64x2_t *partial_sum_sumsq) const
	{
		unsigned filter_size = m_model.xdim * m_model.ydim;
		unsigned nns = m_model.nns;

		float *activation_softmax = activation;
		float *activation_elliott = activation + 8 * nns;

		input_stddev_x4(partial_sum_sumsq + 0, mstd + 0, m_inv_filter_size);
		input_stddev_x4(partial_sum_sumsq + 8, mstd + 4, m_inv_filter_size);

		for (unsigned q = 0; q < (m_use_q2 ? 2U : 1U); ++q) {
			const float *neurons = q ? m_model.neurons_q2 : m_model.neurons_q1;
			const float *bias = q ? m_model.bias_q2 : m_model.bias_q1;

			sgemv_x8_neon(neurons, input, bias, nns * 2, filter_size, activation, nns, mstd + 2 * 8);
			softmax_exp(activation_softmax, 8 * nns);
			wae5_x4(activation_softmax + 0 * nns, activation_elliott + 0 * nns, nns, mstd + 0);
			wae5_x4(activation_softmax + 4 * nns, activation_elliott + 4 * nns, nns, mstd + 4);
		}
	}
public:
	PredictorNEON(const PredictorModel &model, bool use_q2) :
		m_model(create_interleaved_predictor_model(model)),
		m_inv_filter_size{ 1.0 / (m_model.xdim * m_model.ydim) },
		m_use_q2{ use_q2 }
	{
		assert(model.first.xdim * model.first.ydim <= 48 * 6);
	}

	size_t get_tmp_size() const noexcept override
	{
		FakeAllocator alloc;

		alloc.allocate_n<float>(48 * 6 * 8); // input
		alloc.allocate_n<float>(256 * 2 * 8); // activation
		alloc.allocate_n<float>(4 * 8); // mstd

		return alloc.count();
	}

	void process(const float * const src[6], float *dst, const unsigned char *prescreen, void *tmp, unsigned n) const noexcept override
	{
		LinearAllocator alloc{ tmp };

		ptrdiff_t window_offset_y = 3 - static_cast<ptrdiff_t>(m_model.ydim / 2);
		ptrdiff_t window_offset_x = static_cast<ptrdiff_t>(m_model.xdim) / 2 - 1;
		size_t filter_size = static_cast<size_t>(m_model.xdim) * m_model.ydim;

		float *input = alloc.allocate_n<float>(48 * 6 * 8);
		float *activation = alloc.allocate_n<float>(256 * 2 * 8);
		float *mstd = alloc.allocate_n<float>(4 * 8);

		float64x2_t partial_sum_sumsq[16] = {};
		unsigned gathered_idx[8];
		size_t num_gathered = 0;

		for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
			if (prescreen[i])
				continue;

			gather_pixels_neon(src + window_offset_y, i - window_offset_x, m_model.xdim, m_model.ydim, input + num_gathered * filter_size, partial_sum_sumsq + num_gathered * 2);
			gathered_idx[num_gathered] = static_cast<unsigned>(i);
			++num_gathered;

			if (num_gathered == 8) {
				apply_model(input, activation, mstd, partial_sum_sumsq);

				for (ptrdiff_t idx = 0; idx < 8; ++idx) {
					dst[gathered_idx[idx]] = mstd[3 * 8 + idx] * (m_use_q2 ? 0.5f : 1.0f);
				}

				num_gathered = 0;
			}
		}
		if (num_gathered) {
			apply_model(input, activation, mstd, partial_sum_sumsq);

			for (ptrdiff_t idx = 0; idx < static_cast<ptrdiff_t>(num_gathered); ++idx) {
				dst[gathered_idx[idx]] = mstd[3 * 8 + idx] * (m_use_q2 ? 0.5f : 1.0f);
			}
		}
	}
};

} // namespace


void byte_to_float_neon(const void *src, void *dst, size_t n)
{
	const uint8_t *src_p = static_cast<const uint8_t *>(src);
	float *dst_p = static_cast<float *>(dst);

	for (size_t i = 0; i < n - n % 8; i += 8) {
		uint16x8_t x = vmovl_u8(vld1_u8(src_p + i));
		vst1q_f32(dst_p + i + 0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(x))));
		vst1q_f32(dst_p + i + 4, vcvtq_f32_u32(vmovl_high_u16(x)));
	}
	for (size_t i = n - n % 8; i < n; ++i) {
		dst_p[i] = src_p[i];
	}
}

void word_to_float_neon(const void *src, void *dst, size_t n)
{
	const uint16_t *src_p = static_cast<const uint16_t *>(src);
	float *dst_p = static_cast<float *>(dst);

	for (size_t i = 0; i < n - n % 8; i += 8) {
		uint16x8_t x = vld1q_u16(src_p + i);
		vst1q_f32(dst_p + i + 0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(x))));
		vst1q_f32(dst_p + i + 4, vcvtq_f32_u32(vmovl_high_u16(x)));
	}
	for (size_t i = n - n % 8; i < n; ++i) {
		dst_p[i] = src_p[i];
	}
}

void half_to_float_neon(const void *src, void *dst, size_t n)
{
	const uint16_t *src_p = static_cast<const uint16_t *>(src);
	float *dst_p = static_cast<float *>(dst);

	for (size_t i = 0; i < n - n % 8; i += 8) {
		float16x8_t x = vreinterpretq_f16_u16(vld1q_u16(src_p + i));
		vst1q_f32(dst_p + i + 0, vcvt_f32_f16(vget_low_f16(x)));
		vst1q_f32(dst_p + i + 4, vcvt_high_f32_f16(x));
	}
	for (size_t i = n - n % 8; i < n; ++i) {
		float16x4_t x = vreinterpret_f16_u16(vdup_n_u16(src_p[i]));
		dst_p[i] = vgetq_lane_f32(vcvt_f32_f16(x), 0);
	}
}

void float_to_byte_neon(const void *src, void *dst, size_t n)
{
	const float *src_p = static_cast<const float *>(src);
	uint8_t *dst_p = static_cast<uint8_t *>(dst);

	for (size_t i = 0; i < n - n % 8; i += 8) {
		uint32x4_t lo = vcvtnq_u32_f32(vmaxq_f32(vld1q_f32(src_p + i + 0), vdupq_n_f32(0.0f)));
		uint32x4_t hi = vcvtnq_u32_f32(vmaxq_f32(vld1q_f32(src_p + i + 4), vdupq_n_f32(0.0f)));
		uint16x8_t x = vcombine_u16(vqmovn_u32(lo), vqmovn_u32(hi));
		vst1_u8(dst_p + i, vqmovn_u16(x));
	}
	for (size_t i = n - n % 8; i < n; ++i) {
		float x = std::min(std::max(src_p[i], 0.0f), 255.0f);
		dst_p[i] = static_cast<uint8_t>(std::lrint(x));
	}
}

void float_to_word_neon(const void *src, void *dst, size_t n)
{
	const float *src_p = static_cast<const float *>(src);
	uint16_t *dst_p = static_cast<uint16_t *>(dst);

	for (size_t i = 0; i < n - n % 8; i += 8) {
		uint32x4_t lo = vcvtnq_u32_f32(vmaxq_f32(vld1q_f32(src_p + i + 0), vdupq_n_f32(0.0f)));
		uint32x4_t hi = vcvtnq_u32_f32(vmaxq_f32(vld1q_f32(src_p + i + 4), vdupq_n_f32(0.0f)));
		vst1q_u16(dst_p + i, vcombine_u16(vqmovn_u32(lo), vqmovn_u32(hi)));
	}
	for (size_t i = n - n % 8; i < n; ++i) {
		float x = std::min(std::max(src_p[i], 0.0f), 65535.0f);
		dst_p[i] = static_cast<uint16_t>(std::lrint(x));
	}
}

void float_to_half_neon(const void *src, void *dst, size_t n)
{
	const float *src_p = static_cast<const float *>(src);
	uint16_t *dst_p = static_cast<uint16_t *>(dst);

	for (size_t i = 0; i < n - n % 8; i += 8) {
		float16x4_t lo = vcvt_f16_f32(vld1q_f32(src_p + i + 0));
		float16x8_t x = vcvt_high_f16_f32(lo, vld1q_f32(src_p + i + 4));
		vst1q_u16(dst_p + i, vreinterpretq_u16_f16(x));
	}
	for (size_t i = n - n % 8; i < n; ++i) {
		float16x4_t x = vcvt_f16_f32(vdupq_n_f32(src_p[i]));
		dst_p[i] = vget_lane_u16(vreinterpret_u16_f16(x), 0);
	}
}

void cubic_interpolation_neon(const float * const src[4], float *dst, const unsigned char *prescreen, unsigned n)
{
	const float *srcp0 = src[0];
	const float *srcp1 = src[1];
	const float *srcp2 = src[2];
	const float *srcp3 = src[3];

	const float32x4_t k0 = vdupq_n_f32(-3.0f / 32.0f);
	const float32x4_t k1 = vdupq_n_f32(19.0f / 32.0f);

	for (unsigned i = 0; i < n; i += 8) {
		uint16x8_t pscrn_w = vmovl_u8(vld1_u8(prescreen + i));
		uint32x4_t mask_lo = vtstq_u32(vmovl_u16(vget_low_u16(pscrn_w)), vdupq_n_u32(UINT32_MAX));
		uint32x4_t mask_hi = vtstq_u32(vmovl_high_u16(pscrn_w), vdupq_n_u32(UINT32_MAX));

		float32x4_t accum_lo = vmulq_f32(k0, vld1q_f32(srcp0 + i + 0));
		float32x4_t accum_hi = vmulq_f32(k0, vld1q_f32(srcp0 + i + 4));
		accum_lo = vfmaq_f32(accum_lo, k1, vld1q_f32(srcp1 + i + 0));
		accum_hi = vfmaq_f32(accum_hi, k1, vld1q_f32(srcp1 + i + 4));
		accum_lo = vfmaq_f32(accum_lo, k1, vld1q_f32(srcp2 + i + 0));
		accum_hi = vfmaq_f32(accum_hi, k1, vld1q_f32(srcp2 + i + 4));
		accum_lo = vfmaq_f32(accum_lo, k0, vld1q_f32(srcp3 + i + 0));
		accum_hi = vfmaq_f32(accum_hi, k0, vld1q_f32(srcp3 + i + 4));

		accum_lo = vbslq_f32(mask_lo, accum_lo, vld1q_f32(dst + i + 0));
		accum_hi = vbslq_f32(mask_hi, accum_hi, vld1q_f32(dst + i + 4));

		vst1q_f32(dst + i + 0, accum_lo);
		vst1q_f32(dst + i + 4, accum_hi);
	}
}


std::unique_ptr<Prescreener> create_prescreener_old_neon(const PrescreenerOldCoefficients &coeffs, double pixel_half)
{
	return std::make_unique<PrescreenerOldNEON>(coeffs, pixel_half);
}

std::unique_ptr<Prescreener> create_prescreener_new_neon(const PrescreenerNewCoefficients &coeffs, double pixel_half)
{
	return std::make_unique<PrescreenerNewNEON>(coeffs, pixel_half);
}

std::unique_ptr<Predictor> create_predictor_neon(const PredictorModel &model, bool use_q2)
{
	return std::make_unique<PredictorNEON>(model, use_q2);
}

} // namespace znedi3

#endif // ZNEDI3_ARM
