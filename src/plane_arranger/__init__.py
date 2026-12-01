"""
Plane Arranger Module
Handles the unfolding and layout of 3D polyhedral faces onto a 2D plane.
"""

from .connection_graph import ConnectionGraph
from .face_arrangement import arrange_faces_generalized
from .face_mapper import FaceMapper
