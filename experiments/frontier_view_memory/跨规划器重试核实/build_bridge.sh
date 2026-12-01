#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++14 -O2 -fPIC -shared -pthread \
  -I compat -I upstream/m_explore/explore/include \
  -I upstream/navigation/costmap_2d/include -include compat/compile_prerequisites.h \
  upstream/m_explore/explore/src/frontier_search.cpp \
  upstream/navigation/costmap_2d/src/costmap_2d.cpp frontier_bridge.cpp \
  -o libhouseexpo_frontiers.so
