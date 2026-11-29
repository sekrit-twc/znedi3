#ifdef ZNEDI3_ARM

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <arm_neon.h>
#include "kernel_arm.h"

namespace znedi3 {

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

} // namespace znedi3

#endif // ZNEDI3_ARM
