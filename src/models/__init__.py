"""Model definitions (inherited from the parent repo, to be modified here)."""

from .pointnet2_instance_seg import PointNet2InstanceSeg, build_pointnet2_instance_seg_from_config

__all__ = ["PointNet2InstanceSeg", "build_pointnet2_instance_seg_from_config"]
