import torch.nn as nn
import torch
import math


# ===============================
#  CUSTOM LOSS (MSE + SymLog)
# ===============================
class CombinedLoss_SymLog(nn.Module):
    def __init__(self, rate_weight=1.0, thrust_weight=1.0):
        super().__init__()
        self.rate_weight = rate_weight
        self.thrust_weight = thrust_weight
        self.mse = nn.MSELoss()

    def symlog(self, x):
        # Symmetric Log: sign(x) * log(|x| + 1)
        # Handles 0, handles negatives, handles large values.
        # This keeps the shape but compresses huge values.
        return torch.sign(x) * torch.log(torch.abs(x) + 1.0)

    def forward(self, pred_rates, target_rates, pred_thrust, target_thrust):
        # 1. Thrust Loss (MSE on raw values, since Softplus ensures positivity)
        # Thrust is large in comparison to rates (0-30), so MSE works fine.
        loss_thrust = self.mse(pred_thrust, target_thrust)

        # 2. Rates Loss (SymLog MSE)
        # Apply SymLog to BOTH prediction and target before MSE
        # This equalizes the playing field for small vs large rates
        rates_log_pred = self.symlog(pred_rates)
        rates_log_target = self.symlog(target_rates)
        loss_rates = self.mse(rates_log_pred, rates_log_target)

        return self.thrust_weight * loss_thrust + self.rate_weight * loss_rates
    
# ===============================
#  CUSTOM LOSS (MSE + Soft-Relative)
# ===============================
class CombinedLoss_SoftRelative(nn.Module):
    #relative_weight - strength of soft-rel term
    def __init__(self, rate_weight=1.0, thrust_weight=1.0, scale=0.05, relative_weight=0.5):
        super().__init__()
        self.rate_weight = rate_weight
        self.thrust_weight = thrust_weight
        self.scale = scale
        self.relative_weight = relative_weight
        self.mse = nn.MSELoss()

    def soft_relative_mse(self, pred, target, eps=1e-12):
        # Soft relative error:
        #   (pred - target)^2 / (target^2 + scale^2)
        # - behaves like scaled L2 near zero
        # - behaves like relative error for large values
        denom = torch.sqrt(target**2 + self.scale**2)
        return ((pred - target) / (denom + eps))**2

    def forward(self, pred_rates, target_rates, pred_thrust, target_thrust):
        # 1. Thrust Loss (pure MSE)
        # Thrust range ~0.5–14, no small-value issues - at least I believe so
        loss_thrust = self.mse(pred_thrust, target_thrust)

        # 2. Rates Loss
        # Base MSE
        loss_rates_mse = self.mse(pred_rates, target_rates)

        # Soft-relative - boosts precision near zero
        loss_rates_relative = self.soft_relative_mse(pred_rates, target_rates).mean()

        loss_rates = (1-self.relative_weight) * loss_rates_mse + self.relative_weight * loss_rates_relative

        return self.thrust_weight * loss_thrust + self.rate_weight * loss_rates
    
class CombinedLoss_SoftMAE(nn.Module):
    #relative_weight - strength or soft-rel term
    def __init__(self, rate_weight=1.0, thrust_weight=1.0, scale=0.05, relative_weight=0.5):
        super().__init__()
        self.rate_weight = rate_weight
        self.thrust_weight = thrust_weight
        self.scale = scale
        self.relative_weight = relative_weight
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()

    def soft_relative_mae(self, pred, target, eps=1e-12):
        # Soft relative error:
        # - behaves like scaled L1 near zero
        # - behaves like relative error for large values
        element_wise_abs_error = torch.abs(pred - target)
        denom = torch.sqrt(torch.abs(target) + self.scale)
        return (element_wise_abs_error / (denom + eps)).mean()

    def forward(self, pred_rates, target_rates, pred_thrust, target_thrust):
        # 1. Thrust Loss (pure MSE)
        # Thrust range ~0.5–14 (for single motor value), no small-value issues - at least I believe so
        loss_thrust = self.mae(pred_thrust, target_thrust)

        # 2. Rates Loss
        # Base MAE
        loss_rates_mae = self.mae(pred_rates, target_rates)

        # Soft-relative - boosts precision near zero
        loss_rates_relative = self.soft_relative_mae(pred_rates, target_rates)

        loss_rates = (1-self.relative_weight) * loss_rates_mae + self.relative_weight * loss_rates_relative

        return self.thrust_weight * loss_thrust + self.rate_weight * loss_rates
