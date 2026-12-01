#include <explore/frontier_search.h>
#include <costmap_2d/cost_values.h>
#include <cmath>
#include <cstring>
#include <limits>

extern "C" {

struct FrontierRecord {
  int size;
  int begin;
  int count;
  double cost;
  double cx, cy;
  double ix, iy;
  double mx, my;
  double min_distance;
};

// The caller supplies row-major observed occupancy and storage for at most
// one output record and one member index per costmap cell.
int houseexpo_frontiers(const unsigned char* cells, int width, int height,
                        double resolution, double origin_x, double origin_y,
                        double robot_x, double robot_y, FrontierRecord* results,
                        int* members, int capacity) {
  try {
    if (width<=0 || height<=0 || width>1024 || height>1024 ||
        width*height>capacity || !cells || !results || !members ||
        !std::isfinite(resolution) || resolution <= 0.)
      return -1;
    costmap_2d::Costmap2D map(width,height,resolution,origin_x,origin_y,costmap_2d::NO_INFORMATION);
    std::memcpy(map.getCharMap(),cells,width*height);
    frontier_exploration::FrontierSearch search(&map,1e-3,1.,.50);
    geometry_msgs::Point robot;
    robot.x=robot_x;
    robot.y=robot_y;
    const auto ranked=search.searchFrom(robot);
    if (ranked.size()>static_cast<std::size_t>(capacity))
      return -2;
    int used=0;
    for (std::size_t i=0;i<ranked.size();++i) {
      const auto& f=ranked[i];
      const int count=1+static_cast<int>(f.points.size());
      if (count!=static_cast<int>(f.size) || used+count>capacity)
        return -2;
      results[i]={static_cast<int>(f.size),used,count,f.cost,f.centroid.x,
                  f.centroid.y,f.initial.x,f.initial.y,f.middle.x,f.middle.y,
                  f.min_distance};
      auto push=[&](const geometry_msgs::Point& p){
        unsigned int x,y;
        if (!map.worldToMap(p.x,p.y,x,y))
          return false;
        members[used++]=static_cast<int>(map.getIndex(x,y));
        return true;
      };
      // The upstream points vector contains the remaining cells. Preserve
      // the published initial member and the published centroid as returned.
      if (!push(f.initial))
        return -3;
      for (const auto& p:f.points) {
        if (!push(p))
          return -3;
      }
    }
    return static_cast<int>(ranked.size());
  } catch (...) {
    return -4;
  }
}

}
