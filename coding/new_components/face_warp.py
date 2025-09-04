from ..models.face_warp_network import WarpNetwork

class SpatialTransformer3D:
    def __init__(
        self,
        transformation_config,
    ):
        self.geometric_manipulator = WarpNetwork(**transformation_config)

    def __call__(self, origin_representations, origin_structure, target_structure):
        output = self.geometric_manipulator(origin_representations, origin_structure, target_structure)
        return output