#pragma once
// The frontier code uses three default-zero doubles from the generated message.
namespace geometry_msgs {
struct Point {
  double x = 0.;
  double y = 0.;
  double z = 0.;
};
}
