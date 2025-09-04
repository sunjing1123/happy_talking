from ..models.decoder import Decoder

class FeatureRenderer3D:
    def __init__(
        self,
        rendering_config,
    ):
        self.visualization_engine = Decoder(**rendering_config)

    def __call__(self, spatial_features):
        result = self.visualization_engine(spatial_features)
        return result
    