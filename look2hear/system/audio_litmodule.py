import torch
import pytorch_lightning as pl
from torch.optim.lr_scheduler import ReduceLROnPlateau
from collections.abc import MutableMapping
from speechbrain.processing.speech_augmentation import SpeedPerturb

def flatten_dict(d, parent_key="", sep="_"):
    """Flattens a dictionary into a single-level dictionary while preserving
    parent keys. Taken from
    `SO <https://stackoverflow.com/questions/6027558/flatten-nested-dictionaries-compressing-keys>`_

    Args:
        d (MutableMapping): Dictionary to be flattened.
        parent_key (str): String to use as a prefix to all subsequent keys.
        sep (str): String to use as a separator between two key levels.

    Returns:
        dict: Single-level dictionary, flattened.
    """
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, MutableMapping):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


class AudioLightningModule(pl.LightningModule):
    def __init__(
        self,
        audio_model=None,
        video_model=None,
        optimizer=None,
        loss_func=None,
        train_loader=None,
        val_loader=None,
        test_loader=None,
        scheduler=None,
        config=None,
    ):
        super().__init__()
        self.audio_model = audio_model
        self.video_model = video_model
        self.optimizer = optimizer
        self.loss_func = loss_func
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scheduler = scheduler
        self.config = {} if config is None else config
        # Speed Aug
        self.speedperturb = SpeedPerturb(
            self.config["datamodule"]["data_config"]["sample_rate"],
            speeds=[95, 100, 105],
            perturb_prob=1.0
        )
        # Save lightning"s AttributeDict under self.hparams
        self.default_monitor = "val_loss/dataloader_idx_0"
        self.save_hyperparameters(self.config_to_hparams(self.config))
        # self.print(self.audio_model)
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self._manual_plateau_scheduler = None
        self._loss_ema = None  # EMA of |separation loss| for SIGReg scaling
        

    def forward(self, wav, mouth=None):
        """Applies forward pass of the model.

        Returns:
            :class:`torch.Tensor`
        """
        return self.audio_model(wav)

    def on_train_epoch_start(self):
        pass

    def training_step(self, batch, batch_nb):
        mixtures, targets, _ = batch
        setattr(self.audio_model, "_current_epoch", int(self.current_epoch))
        
        new_targets = []
        min_len = -1
        if self.config["training"]["SpeedAug"] == True:
            with torch.no_grad():
                for i in range(targets.shape[1]):
                    new_target = self.speedperturb(targets[:, i, :])
                    new_targets.append(new_target)
                    if i == 0:
                        min_len = new_target.shape[-1]
                    else:
                        if new_target.shape[-1] < min_len:
                            min_len = new_target.shape[-1]

                targets = torch.zeros(
                            targets.shape[0],
                            targets.shape[1],
                            min_len,
                            device=targets.device,
                            dtype=torch.float,
                        )
                for i, new_target in enumerate(new_targets):
                    targets[:, i, :] = new_targets[i][:, 0:min_len]
                    
                mixtures = targets.sum(1)
        # print(mixtures.shape)
        setattr(self.audio_model, "_current_epoch", int(self.current_epoch))
        est_sources = self(mixtures)
        loss = self.loss_func["train"](est_sources, targets)

        with torch.no_grad():
            loss_abs = loss.detach().abs()
            if self._loss_ema is None:
                self._loss_ema = loss_abs.item()
            else:
                self._loss_ema = 0.99 * self._loss_ema + 0.01 * loss_abs.item()

        # Legacy SIGReg path for older configs.
        sigreg_loss = getattr(self.audio_model, '_sigreg_loss', None)
        legacy_sigreg_enabled = (
            getattr(self.audio_model, 'sigreg_lambda', 0.0) > 0
            and getattr(self.audio_model, 'band_sigreg_target_ratio', 0.0) <= 0
        )
        if legacy_sigreg_enabled and sigreg_loss is not None and sigreg_loss > 0:
            sigreg_target_ratio = 0.10
            warmup = min(1.0, self.current_epoch / 12)
            adaptive_lambda = sigreg_target_ratio * self._loss_ema / (sigreg_loss.detach() + 1e-6)
            loss = loss + warmup * adaptive_lambda * sigreg_loss
            self.log("sigreg_loss", sigreg_loss.detach(), on_epoch=True,
                     prog_bar=True, sync_dist=True, logger=True)

        band_sigreg_loss = getattr(self.audio_model, '_band_sigreg_loss', None)
        band_collapse_loss = getattr(self.audio_model, '_band_collapse_loss', None)
        band_target_ratio = getattr(self.audio_model, 'band_sigreg_target_ratio', 0.0)
        band_fixed_lambda = getattr(self.audio_model, 'band_collapse_lambda', 0.0)
        band_feature_sigreg_lambda = getattr(self.audio_model, 'band_feature_sigreg_lambda', 0.0)
        band_feature_sigreg_start_factor = getattr(self.audio_model, 'band_feature_sigreg_start_factor', 0.25)
        band_feature_sigreg_full_epoch = max(0, int(getattr(self.audio_model, 'band_feature_sigreg_full_epoch', 10)))
        band_smooth_loss = getattr(self.audio_model, '_band_smooth_loss', None)
        band_smooth_lambda = getattr(self.audio_model, 'band_smooth_lambda', 0.0)
        band_smooth_warmup_epochs = max(0, int(getattr(self.audio_model, 'band_smooth_warmup_epochs', 0)))

        if band_sigreg_loss is not None and band_feature_sigreg_lambda > 0:
            if band_feature_sigreg_full_epoch == 0:
                sigreg_schedule = 1.0
            else:
                sigreg_schedule = min(1.0, self.current_epoch / band_feature_sigreg_full_epoch)
            sigreg_schedule = band_feature_sigreg_start_factor + (1.0 - band_feature_sigreg_start_factor) * sigreg_schedule
            loss = loss + sigreg_schedule * band_feature_sigreg_lambda * band_sigreg_loss
            self.log("band_feature_sigreg_lambda", torch.tensor(band_feature_sigreg_lambda, device=loss.device),
                     on_epoch=True, prog_bar=False, sync_dist=True, logger=True)
            self.log("band_feature_sigreg_weighted",
                     (sigreg_schedule * band_feature_sigreg_lambda * band_sigreg_loss).detach(),
                     on_epoch=True, prog_bar=False, sync_dist=True, logger=True)
            self.log("band_sigreg_loss", band_sigreg_loss.detach(), on_epoch=True,
                     prog_bar=True, sync_dist=True, logger=True)

        if band_smooth_loss is not None and band_smooth_lambda > 0:
            smooth_schedule = 1.0 if band_smooth_warmup_epochs == 0 else min(1.0, self.current_epoch / band_smooth_warmup_epochs)
            loss = loss + smooth_schedule * band_smooth_lambda * band_smooth_loss
            self.log("band_smooth_lambda", torch.tensor(band_smooth_lambda, device=loss.device),
                     on_epoch=True, prog_bar=False, sync_dist=True, logger=True)
            self.log("band_smooth_weighted", (smooth_schedule * band_smooth_lambda * band_smooth_loss).detach(),
                     on_epoch=True, prog_bar=False, sync_dist=True, logger=True)
            self.log("band_smooth_loss", band_smooth_loss.detach(), on_epoch=True,
                     prog_bar=True, sync_dist=True, logger=True)

        if band_collapse_loss is not None and band_fixed_lambda > 0:
            start_epoch = max(0, int(getattr(self.audio_model, 'band_collapse_start_epoch', 0)))
            full_epoch = getattr(self.audio_model, 'band_collapse_full_epoch', None)
            if full_epoch is None:
                full_epoch = max(0, int(getattr(self.audio_model, 'band_sigreg_warmup_epochs', 12)))
            if full_epoch <= start_epoch:
                collapse_schedule = 1.0 if self.current_epoch >= start_epoch else 0.0
            elif self.current_epoch <= start_epoch:
                collapse_schedule = 0.0
            else:
                collapse_schedule = min(1.0, (self.current_epoch - start_epoch) / (full_epoch - start_epoch))
            loss = loss + collapse_schedule * band_fixed_lambda * band_collapse_loss
            self.log("band_collapse_lambda", torch.tensor(band_fixed_lambda, device=loss.device),
                     on_epoch=True, prog_bar=False, sync_dist=True, logger=True)
            self.log("band_collapse_weighted", (collapse_schedule * band_fixed_lambda * band_collapse_loss).detach(),
                     on_epoch=True, prog_bar=False, sync_dist=True, logger=True)
            self.log("band_collapse_schedule", torch.tensor(float(collapse_schedule), device=loss.device),
                     on_epoch=True, prog_bar=False, sync_dist=True, logger=True)
        elif band_sigreg_loss is not None and band_target_ratio > 0:
            warmup_epochs = max(0, int(getattr(self.audio_model, 'band_sigreg_warmup_epochs', 12)))
            warmup = 1.0 if warmup_epochs == 0 else min(1.0, self.current_epoch / warmup_epochs)
            band_weight = band_target_ratio * self._loss_ema / (band_sigreg_loss.detach() + 1e-6)
            loss = loss + warmup * band_weight * band_sigreg_loss
            self.log("band_sigreg_loss", band_sigreg_loss.detach(), on_epoch=True,
                     prog_bar=True, sync_dist=True, logger=True)

        if band_collapse_loss is not None:
            self.log("band_collapse_loss", band_collapse_loss.detach(), on_epoch=True,
                     prog_bar=True, sync_dist=True, logger=True)

        adaptivity_reward = getattr(self.audio_model, '_adaptivity_reward', None)
        adaptivity_target_ratio = getattr(self.audio_model, 'adaptivity_reg_target_ratio', 0.0)
        if adaptivity_reward is not None and adaptivity_target_ratio > 0:
            warmup_epochs = max(0, int(getattr(self.audio_model, 'adaptivity_reg_warmup_epochs', 0)))
            warmup = 1.0 if warmup_epochs == 0 else min(1.0, self.current_epoch / warmup_epochs)
            adapt_weight = adaptivity_target_ratio * self._loss_ema / (adaptivity_reward.detach() + 1e-6)
            loss = loss - warmup * adapt_weight * adaptivity_reward
            self.log("adaptivity_reward", adaptivity_reward.detach(), on_epoch=True,
                     prog_bar=True, sync_dist=True, logger=True)

        adaptivity = getattr(self.audio_model, '_adaptivity', None)
        if adaptivity is not None:
            self.log("adaptivity", adaptivity, on_epoch=True,
                     prog_bar=True, sync_dist=True, logger=True)
            self.log("adaptivity_l2", adaptivity, on_epoch=True,
                     prog_bar=False, sync_dist=True, logger=True)

        band_cosine = getattr(self.audio_model, '_band_cosine_offdiag', None)
        if band_cosine is not None:
            self.log("band_cosine_offdiag", band_cosine, on_epoch=True,
                     prog_bar=False, sync_dist=True, logger=True)

        band_eff_rank = getattr(self.audio_model, '_band_eff_rank', None)
        if band_eff_rank is not None:
            self.log("band_eff_rank", band_eff_rank, on_epoch=True,
                     prog_bar=False, sync_dist=True, logger=True)

        self.log(
            "train_loss",
            loss,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            logger=True,
        )

        return {"loss": loss}


    def validation_step(self, batch, batch_nb, dataloader_idx):
        setattr(self.audio_model, "_current_epoch", int(self.current_epoch))
        # cal val loss
        if dataloader_idx == 0:
            mixtures, targets, _ = batch
            # print(mixtures.shape)
            est_sources = self(mixtures)
            loss = self.loss_func["val"](est_sources, targets)
            self.log(
                "val_loss",
                loss,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                logger=True,
            )
            
            self.validation_step_outputs.append(loss)
            
            return {"val_loss": loss}

        # cal test loss
        if (self.trainer.current_epoch) % 10 == 0 and dataloader_idx == 1:
            mixtures, targets, _ = batch
            # print(mixtures.shape)
            est_sources = self(mixtures)
            tloss = self.loss_func["val"](est_sources, targets)
            self.log(
                "test_loss",
                tloss,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                logger=True,
            )
            self.test_step_outputs.append(tloss)
            return {"test_loss": tloss}

    def on_validation_epoch_end(self):
        # val
        avg_loss = torch.stack(self.validation_step_outputs).mean()
        val_loss = torch.mean(self.all_gather(avg_loss))
        self.log(
            "lr",
            self.optimizer.param_groups[0]["lr"],
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.logger.experiment.log(
            {"learning_rate": self.optimizer.param_groups[0]["lr"], "epoch": self.current_epoch}
        )
        self.logger.experiment.log(
            {"val_pit_sisnr": -val_loss, "epoch": self.current_epoch}
        )

        # test
        if (self.trainer.current_epoch) % 10 == 0:
            avg_loss = torch.stack(self.test_step_outputs).mean()
            test_loss = torch.mean(self.all_gather(avg_loss))
            self.logger.experiment.log(
                {"test_pit_sisnr": -test_loss, "epoch": self.current_epoch}
            )
        # Manually step ReduceLROnPlateau when Lightning doesn't manage it
        # (needed when check_val_every_n_epoch > 1)
        if self._manual_plateau_scheduler is not None:
            self._manual_plateau_scheduler.step(val_loss)

        self.validation_step_outputs.clear()  # free memory
        self.test_step_outputs.clear()  # free memory

    def configure_optimizers(self):
        """Initialize optimizers, batch-wise and epoch-wise schedulers."""
        if self.scheduler is None:
            return self.optimizer

        if not isinstance(self.scheduler, (list, tuple)):
            self.scheduler = [self.scheduler]  # support multiple schedulers

        # When validation is skipped some epochs (check_val_every_n_epoch > 1),
        # ReduceLROnPlateau crashes because Lightning checks for val_loss before
        # calling lr_scheduler_step. Handle it manually instead.
        check_val_n = self.config.get("training", {}).get("check_val_every_n_epoch", 1)
        self._manual_plateau_scheduler = None

        epoch_schedulers = []
        for sched in self.scheduler:
            if not isinstance(sched, dict):
                if isinstance(sched, ReduceLROnPlateau) and check_val_n > 1:
                    # Don't give to Lightning - we'll step it manually
                    self._manual_plateau_scheduler = sched
                    continue
                if isinstance(sched, ReduceLROnPlateau):
                    sched = {"scheduler": sched, "monitor": self.default_monitor}
                epoch_schedulers.append(sched)
            else:
                sched.setdefault("monitor", self.default_monitor)
                sched.setdefault("frequency", 1)
                # Backward compat
                if sched["interval"] == "batch":
                    sched["interval"] = "step"
                assert sched["interval"] in [
                    "epoch",
                    "step",
                ], "Scheduler interval should be either step or epoch"
                epoch_schedulers.append(sched)
        if not epoch_schedulers:
            return self.optimizer
        return [self.optimizer], epoch_schedulers
    
    def train_dataloader(self):
        """Training dataloader"""
        return self.train_loader

    def val_dataloader(self):
        """Validation dataloader"""
        return [self.val_loader, self.test_loader]

    def on_save_checkpoint(self, checkpoint):
        """Overwrite if you want to save more things in the checkpoint."""
        checkpoint["training_config"] = self.config
        return checkpoint

    @staticmethod
    def config_to_hparams(dic):
        """Sanitizes the config dict to be handled correctly by torch
        SummaryWriter. It flatten the config dict, converts ``None`` to
        ``"None"`` and any list and tuple into torch.Tensors.

        Args:
            dic (dict): Dictionary to be transformed.

        Returns:
            dict: Transformed dictionary.
        """
        dic = flatten_dict(dic)
        for k, v in dic.items():
            if v is None:
                dic[k] = str(v)
            elif isinstance(v, (list, tuple)):
                if len(v) > 0 and isinstance(v[0], str):
                    dic[k] = str(v)
                else:
                    dic[k] = torch.tensor(v)
        return dic
