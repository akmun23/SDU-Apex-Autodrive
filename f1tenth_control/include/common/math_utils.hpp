#ifndef F1TENTH_CONTROL_MATH_UTILS_HPP_
#define F1TENTH_CONTROL_MATH_UTILS_HPP_

#include <cstddef>
#include <vector>

namespace f1tenth_control {
namespace math {

std::vector<double> medianFilter(const std::vector<double>& data, std::size_t window_size);

}  // namespace math
}  // namespace f1tenth_control

#endif  // F1TENTH_CONTROL_MATH_UTILS_HPP_
