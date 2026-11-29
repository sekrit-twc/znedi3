#ifdef ZNEDI3_ARM

#include "cpuinfo.h"
#include "kernel.h"
#include "kernel_arm.h"
#include "znedi3_impl.h"

namespace znedi3 {

pixel_io_func select_pixel_io_func_arm(PixelType in, PixelType out, CPUClass cpu)
{
	return nullptr;
}

interpolate_func select_interpolate_func_arm(CPUClass cpu)
{
	return nullptr;
}

std::unique_ptr<Prescreener> create_prescreener_old_arm(const PrescreenerOldCoefficients &coeffs, double pixel_half, CPUClass cpu)
{
	return nullptr;
}

std::unique_ptr<Prescreener> create_prescreener_new_arm(const PrescreenerNewCoefficients &coeffs, double pixel_half, CPUClass cpu)
{
	return nullptr;
}

std::unique_ptr<Predictor> create_predictor_arm(const PredictorModel &model, bool use_q2, CPUClass cpu)
{
	return nullptr;
}

} // namespace znedi3

#endif // ZNEDI3_ARM
