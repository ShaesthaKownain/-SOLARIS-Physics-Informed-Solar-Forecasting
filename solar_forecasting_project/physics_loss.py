"""
physics_loss.py
===============
Physics-informed regularisation terms for SOLARIS.

Core idea
─────────
Solar irradiance at the Earth's surface is bounded above by:

    I_clear(t) = I₀ · cos(θ_z(t))

where
    I₀       = 1361 W/m²  (solar constant)
    θ_z(t)   = solar zenith angle at timestep t

At night (cos θ_z ≤ 0) irradiance MUST be ≈ 0.
During the day it CANNOT exceed the clear-sky envelope.

We add two penalty terms to the MSE loss:

1. Night penalty  — penalise any positive prediction when the sun is below
   the horizon (cos_zenith ≤ night_threshold).

2. Envelope penalty — penalise predictions that exceed the clear-sky GHI
   (physically impossible, e.g. predicting 2000 W/m² on a clear day).

Total training loss
───────────────────
    L = MSE(ŷ, y)
      + λ_night    · L_night(ŷ, cos_zenith)
      + λ_envelope · L_envelope(ŷ, clear_sky_ghi)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsLoss(nn.Module):
    """
    Combined physics-informed regularisation loss.

    Parameters
    ----------
    lambda_night    : Weight for the night-time irradiance penalty
    lambda_envelope : Weight for the clear-sky envelope penalty
    night_threshold : cos(zenith) value below which it is considered night
                      (default 0.0 → strictly below horizon)
    """

    def __init__(
        self,
        lambda_night:    float = 0.5,
        lambda_envelope: float = 0.3,
        night_threshold: float = 0.0,
    ):
        super().__init__()
        self.lambda_night    = lambda_night
        self.lambda_envelope = lambda_envelope
        self.night_threshold = night_threshold

    # ── Individual penalty terms ───────────────────────────────────────────────

    @staticmethod
    def night_penalty(
        predictions:    torch.Tensor,   # (B, 1) normalised irradiance
        cos_zenith:     torch.Tensor,   # (B,)   or (B, 1)
        threshold:      float = 0.0,
    ) -> torch.Tensor:
        """
        Penalise positive irradiance predictions when sun is below horizon.

        penalty = mean( ReLU(ŷ)  for samples where cos_zenith ≤ threshold )

        We use ReLU(ŷ) so only positive predictions are penalised —
        a zero or negative prediction at night is physically correct.
        """
        cos_z  = cos_zenith.view(-1)          # (B,)
        preds  = predictions.view(-1)         # (B,)

        night_mask = (cos_z <= threshold)

        if night_mask.sum() == 0:
            return torch.tensor(0.0, device=predictions.device,
                                requires_grad=True)

        night_preds = preds[night_mask]
        # Penalise any positive prediction at night
        penalty = F.relu(night_preds).mean()
        return penalty

    @staticmethod
    def envelope_penalty(
        predictions:   torch.Tensor,   # (B, 1) normalised irradiance
        clear_sky_ghi: torch.Tensor,   # (B,)   or (B, 1) normalised clear-sky
    ) -> torch.Tensor:
        """
        Penalise predictions exceeding the clear-sky upper bound.

        penalty = mean( ReLU(ŷ - clear_sky) )

        Both tensors must be in the same normalised space.
        """
        preds  = predictions.view(-1)
        cs_ghi = clear_sky_ghi.view(-1)

        # Excess above clear-sky envelope
        excess  = F.relu(preds - cs_ghi)
        return excess.mean()

    # ── Combined loss ──────────────────────────────────────────────────────────

    def forward(
        self,
        predictions:   torch.Tensor,   # (B, 1)
        targets:       torch.Tensor,   # (B, 1)
        cos_zenith:    torch.Tensor,   # (B,)
        clear_sky_ghi: torch.Tensor,   # (B,)
    ) -> dict[str, torch.Tensor]:
        """
        Compute total loss = MSE + λ_night·L_night + λ_envelope·L_envelope.

        Returns a dict so the caller can log individual components:
            {
                'total':    total loss (backpropagated),
                'mse':      MSE component,
                'night':    night penalty (unweighted),
                'envelope': envelope penalty (unweighted),
            }
        """
        mse_loss = F.mse_loss(predictions, targets)

        l_night = self.night_penalty(
            predictions, cos_zenith, self.night_threshold
        )
        l_envelope = self.envelope_penalty(predictions, clear_sky_ghi)

        total = (mse_loss
                 + self.lambda_night    * l_night
                 + self.lambda_envelope * l_envelope)

        return {
            "total":    total,
            "mse":      mse_loss.detach(),
            "night":    l_night.detach(),
            "envelope": l_envelope.detach(),
        }


# ── Helper: extract physics tensors from a batch ──────────────────────────────
def extract_physics_features(
    x_batch:         torch.Tensor,     # (B, T, F)
    cos_zenith_idx:  int,              # column index of cos_zenith in F
    clear_sky_idx:   int,              # column index of clear_sky_ghi in F
    use_last: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pull cos_zenith and clear_sky_ghi from the input batch.

    When use_last=True  → use the LAST timestep of the window
                           (closest to the forecast target).
    When use_last=False → use the MEAN over the window
                           (smoother physics signal).

    Returns
    -------
    cos_zenith    : (B,)
    clear_sky_ghi : (B,)
    """
    if use_last:
        cos_z  = x_batch[:, -1, cos_zenith_idx]
        cs_ghi = x_batch[:, -1, clear_sky_idx]
    else:
        cos_z  = x_batch[:, :, cos_zenith_idx].mean(dim=1)
        cs_ghi = x_batch[:, :, clear_sky_idx].mean(dim=1)

    return cos_z, cs_ghi


# ── Sanity check ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    torch.manual_seed(0)
    B = 16

    preds   = torch.randn(B, 1)
    targets = torch.randn(B, 1)
    cos_z   = torch.rand(B) * 2 - 0.5   # mix of day and night
    cs_ghi  = torch.rand(B) * 0.8       # normalised clear-sky values

    loss_fn = PhysicsLoss(lambda_night=0.5, lambda_envelope=0.3)
    losses  = loss_fn(preds, targets, cos_z, cs_ghi)

    for k, v in losses.items():
        print(f"  {k:12s}: {v.item():.4f}")

    # Verify gradient flows through 'total'
    losses["total"].backward()
    print("  Gradient check: PASSED")
