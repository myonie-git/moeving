"""Optional wafer-scale mesh backend: 2-D mesh topology, XY routing and the causal chunk network."""

from moeving.evaluator.mesh.config import TopologyConfig
from moeving.evaluator.mesh.link import Link, TileId
from moeving.evaluator.mesh.mesh2d import Mesh2D
from moeving.evaluator.mesh.routing import RouteFunction, RoutingPolicy, XYRouting, build_routing

__all__ = ["Link", "Mesh2D", "RouteFunction", "RoutingPolicy", "TileId", "TopologyConfig", "XYRouting", "build_routing"]
