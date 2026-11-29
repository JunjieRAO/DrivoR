import torch

from navsim.agents.drivoR.drivor_agent import DrivoRAgent
from navsim.agents.drivoR.drivor_model import DrivoRModel
from navsim.agents.drivoR.fm_generator import FlowMatchingGenerator
from navsim.agents.drivoR.layers.losses.drivor_loss import DrivoRLoss


class DrivoRFMModel(DrivoRModel):
    def _build_generator(self, config):
        if config.long_trajectory_additional_poses > 0:
            raise ValueError("FM uses the original trajectory time grid; disable trajectory_long")
        if config.agent_pred or config.area_pred or config.bev_map or config.bev_agent:
            raise ValueError("FM baseline supports the original six metric heads without auxiliary tasks")
        self.fm_generator = FlowMatchingGenerator(config)

    def _build_trajectory_heads(self, config):
        pass

    def generate_proposals(self, features, ego_token, scene_features):
        ego_status = features["ego_status"][:, -1]
        proposals = self.fm_generator.sample(scene_features, ego_status)
        output = {"proposals": proposals, "proposal_list": [proposals]}
        if self.training:
            output["fm_scene_features"] = scene_features
        return output


class DrivoRFMLoss(DrivoRLoss):
    def forward(self, targets, pred, config, scoring_function=None):
        proposals = pred["proposals"].detach()
        final_scores, best_scores, target_scores, gt_states, gt_valid, gt_ego_areas = scoring_function(
            targets, proposals, test=False
        )
        l2_distance = -((proposals - targets["trajectory"][:, None]) ** 2) / 0.5
        sub_losses, score_loss, pred_ce_loss, pred_l1_loss, pred_area_loss = self.score_loss(
            pred["pred_logit"], pred["pred_logit2"], pred["pred_agents_states"],
            pred["pred_area_logit"], target_scores, gt_states, gt_valid,
            gt_ego_areas, l2_distance.detach(),
        )
        top = pred["pdm_score"].detach().argmax(dim=1)
        selected_score = final_scores.gather(1, top[:, None]).mean()
        fm_cfg = config.fm
        goal_loss_weight = float(fm_cfg.get("goal_loss_weight", 1.0)) if hasattr(fm_cfg, "get") else float(getattr(fm_cfg, "goal_loss_weight", 1.0))
        goal_loss = pred.get("fm_goal_loss", pred["fm_loss"].new_zeros(()))
        loss = self.final_score_weight * score_loss
        loss = loss + pred["fm_loss"] + fm_cfg.traj_loss_weight * pred["fm_trajectory_loss"] + goal_loss_weight * goal_loss
        result = {
            "loss": loss,
            "fm_loss": pred["fm_loss"],
            "trajectory_loss": pred["fm_trajectory_loss"],
            "goal_loss": goal_loss,
            "final_score_loss": score_loss,
            "score": selected_score,
            "best_score": best_scores.mean(),
            "pred_ce_loss": pred_ce_loss,
            "pred_l1_loss": pred_l1_loss,
            "pred_area_loss": pred_area_loss,
        }
        result.update(zip(
            ["da_loss", "ttc_loss", "noc_loss", "progress_loss", "ddc_loss", "comfort_loss"],
            sub_losses,
        ))
        return result


class DrivoRFMAgent(DrivoRAgent):
    model_class = DrivoRFMModel

    def compute_loss(self, features, targets, pred):
        losses = self._drivor_model.fm_generator.compute_losses(
            pred["fm_scene_features"], features["ego_status"][:, -1], targets["trajectory"],
            p2_targets=targets if getattr(self._config.fm, "p2_multigoal", False) else None,
        )
        pred = dict(
            pred,
            fm_loss=losses["fm_loss"],
            fm_trajectory_loss=losses["trajectory_loss"],
            fm_goal_loss=losses["goal_loss"],
        )
        return self.loss(targets, pred, self._config, self.compute_score)
