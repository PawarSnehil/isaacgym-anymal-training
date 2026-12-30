"""Estimate a local slope without erasing sudden changes in ground height."""


class SupportPlane:
    def __init__(self, points):
        xy = points[0, :, :2]
        # The centred rectangular scan makes the two LS columns orthogonal.
        support = ((xy[:, 0].abs() <= 0.51) & (xy[:, 1].abs() <= 0.31)).float()[:, None]
        self.design = xy * support / (xy.square() * support).sum(0)
        self.xy = xy.T
        self.near = support.T

    def __call__(self, z, strength):
        relative = z - z[:, 93:94]
        slope = relative @ self.design
        plane = slope @ self.xy
        error = ((relative - plane).abs() * self.near).amax(1, keepdim=True)
        # A cliff through the footprint or a very steep slope cancels compensation.
        reliable = ((0.047 - error) / 0.025).clamp(0, 1) * (
            (0.29 - slope.norm(dim=1, keepdim=True)) / 0.09
        ).clamp(0, 1)
        change = plane.clamp(-0.075, 0.075) * reliable * strength
        # Distant steps can be outside the fit. Never flatten a discontinuity.
        change = change * ((0.055 - (relative - plane).abs()) / 0.03).clamp(0, 1)
        return z - change, change.abs().amax(1, keepdim=True)
