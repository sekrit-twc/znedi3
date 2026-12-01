#pragma once

#ifdef ZNEDI3_ARM

#ifndef ZNEDI3_ARM_KERNEL_ARM_H_
#define ZNEDI3_ARM_KERNEL_ARM_H_

#include <memory>
#include <utility>
#include "alloc.h"
#include "kernel.h"
#include "weights.h"

namespace znedi3 {

enum class CPUClass;
enum class PixelType;

// NEON
void byte_to_float_neon(const void *src, void *dst, size_t n);
void word_to_float_neon(const void *src, void *dst, size_t n);
void half_to_float_neon(const void *src, void *dst, size_t n);
void float_to_byte_neon(const void *src, void *dst, size_t n);
void float_to_word_neon(const void *src, void *dst, size_t n);
void float_to_half_neon(const void *src, void *dst, size_t n);

void cubic_interpolation_neon(const float * const src[4], float *dst, const unsigned char *prescreen, unsigned n);

std::unique_ptr<Prescreener> create_prescreener_old_neon(const PrescreenerOldCoefficients &coeffs, double pixel_half);
std::unique_ptr<Prescreener> create_prescreener_new_neon(const PrescreenerNewCoefficients &coeffs, double pixel_half);
std::unique_ptr<Predictor> create_predictor_neon(const PredictorModel &model, bool use_q2);


pixel_io_func select_pixel_io_func_arm(PixelType in, PixelType out, CPUClass cpu);
interpolate_func select_interpolate_func_arm(CPUClass cpu);

std::unique_ptr<Prescreener> create_prescreener_old_arm(const PrescreenerOldCoefficients &coeffs, double pixel_half, CPUClass cpu);
std::unique_ptr<Prescreener> create_prescreener_new_arm(const PrescreenerNewCoefficients &coeffs, double pixel_half, CPUClass cpu);
std::unique_ptr<Predictor> create_predictor_arm(const PredictorModel &model, bool use_q2, CPUClass cpu);

} // namespace znedi3

#endif // ZNEDI3_ARM_KERNEL_ARM_H_

#endif // ZNEDI3_ARM
