import os
import sys
import time
import torch
from torch import Tensor
import argparse
import json
import look2hear.datas
import look2hear.models
import look2hear.system
import look2hear.losses
import look2hear.metrics
import look2hear.utils
from look2hear.system import make_optimizer
from dataclasses import dataclass
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.loggers.wandb import WandbLogger
from pytorch_lightning.strategies.ddp import DDPStrategy
from collections.abc import MutableMapping
from pytorch_lightning.utilities import rank_zero_only

import signal
import subprocess
import warnings

warnings.filterwarnings("ignore")

# Wall-clock start time for time-limit logic
_JOB_START_TIME = time.time()
_TIME_LIMIT_SECONDS = int(os.environ.get("TIGER_TIME_LIMIT_SECS", 0))  # 0 = disabled


@rank_zero_only
def print_only(message: str):
    print(message)


def _fmt_time(seconds):
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


class SimpleProgressCallback(Callback):
    """Log-friendly progress: one line per update, no ANSI codes."""

    def __init__(self, log_every_n_steps=50):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self._train_start = None
        self._epoch_start = None
        self._last_log_time = None

    def on_train_start(self, trainer, pl_module):
        self._train_start = time.time()
        self._last_log_time = self._train_start
        if not trainer.is_global_zero:
            return
        total_epochs = trainer.max_epochs or "?"
        print(f"[TRAIN] Starting training for {total_epochs} epochs", flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        self._epoch_start = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero:
            return
        step = batch_idx + 1
        total = trainer.num_training_batches
        if step % self.log_every_n_steps != 0 and step != total:
            return
        now = time.time()
        step_time = _fmt_time(now - self._last_log_time)
        self._last_log_time = now
        elapsed = _fmt_time(now - self._train_start)
        epoch = trainer.current_epoch
        max_ep = trainer.max_epochs or "?"
        left = total - step
        loss = trainer.callback_metrics.get("train_loss")
        loss_str = f"  loss={loss:.4f}" if loss is not None else ""
        sigreg = trainer.callback_metrics.get("sigreg_loss")
        sigreg_str = f"  sigreg={sigreg:.4f}" if sigreg is not None else ""
        adapt = trainer.callback_metrics.get("adaptivity")
        adapt_str = f"  adapt={adapt:.6f}" if adapt is not None else ""
        lr = pl_module.optimizers().param_groups[0]["lr"]
        lr_str = f"  lr={lr:.6f}"
        mem_str = ""
        if torch.cuda.is_available():
            mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
            mem_str = f"  gpu_mem={mem_gb:.1f}GB"
        print(
            f"[TRAIN] epoch {epoch}/{max_ep}  step {step}/{total}  "
            f"left={left}  elapsed={elapsed}  step_time={step_time}"
            f"{loss_str}{sigreg_str}{adapt_str}{lr_str}{mem_str}",
            flush=True,
        )

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        now = time.time()
        ep_time = _fmt_time(now - self._epoch_start) if self._epoch_start else "?"
        total_time = _fmt_time(now - self._train_start) if self._train_start else "?"
        epoch = trainer.current_epoch
        metrics = {k: v.item() if hasattr(v, "item") else v
                   for k, v in trainer.callback_metrics.items()
                   if not k.startswith("_")}
        metrics_str = "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                for k, v in metrics.items())
        print(
            f"[TRAIN] epoch {epoch} done in {ep_time}  total={total_time}  {metrics_str}",
            flush=True,
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        val_loss = trainer.callback_metrics.get("val_loss/dataloader_idx_0")
        if val_loss is not None:
            print(f"[VAL] epoch {trainer.current_epoch}  val_loss={val_loss:.4f}", flush=True)


class TimeLimitCallback(Callback):
    """Stop training cleanly before Slurm kills the job, and auto-resubmit."""

    def __init__(self, time_limit_secs, resubmit_script=None):
        super().__init__()
        self.time_limit_secs = time_limit_secs
        self.resubmit_script = resubmit_script  # e.g. "train.slurm"
        self._stopped = False

    def on_train_epoch_end(self, trainer, pl_module):
        if self.time_limit_secs <= 0:
            return
        elapsed = time.time() - _JOB_START_TIME
        remaining = self.time_limit_secs - elapsed
        print(f"[TIMER] elapsed={_fmt_time(elapsed)}  remaining={_fmt_time(max(0, remaining))}", flush=True)
        # Stop if less than 30 min remain (enough margin for checkpoint save + val)
        if remaining < 1800:
            print(f"[TIMER] Less than 30min remaining. Stopping training to save checkpoint.", flush=True)
            trainer.should_stop = True
            self._stopped = True

    def on_train_end(self, trainer, pl_module):
        if not self._stopped or not self.resubmit_script:
            return
        if not trainer.is_global_zero:
            return
        # Auto-resubmit (rank 0 only). Only preserve identifiers that must
        # carry across the chain (job-name, original SLURM ID, W&B run ID,
        # config file). Partition/account/nodelist are NOT carried — past
        # incidents had child jobs inherit a 4-GPU-quota account or a
        # single-node nodelist, causing DDP rendezvous timeouts.
        # train.slurm's #SBATCH directives (--gres=gpu:8, killable partition,
        # n-202..n-205 nodelist) are authoritative for resource sizing.
        try:
            job_name = os.environ.get("TIGER_JOB_NAME", "tiger-train")
            config_file = os.environ.get("CONFIG_FILE", "")
            wandb_run_id = os.environ.get("TIGER_WANDB_RUN_ID", "")
            # Optional: only used when explicitly set (e.g. for restricting
            # a specific run to a subset of regular nodes). Past chains that
            # had TIGER_NODELIST=s-002 (single 4-GPU node) would fail; the
            # user must opt in by setting this when submitting.
            nodelist = os.environ.get("TIGER_NODELIST", "")

            # NOTE: do NOT include TIGER_NODELIST in the inline --export list.
            # sbatch's --export uses comma as the separator between assignments,
            # so a value like "n-202,n-205" gets mangled to "n-202" mid-parse
            # ("Invalid node name specified" on the next resubmit). Instead,
            # rely on --export=ALL to propagate TIGER_NODELIST from the parent
            # process env (it's already set there by the original submitter
            # and inherited by the child sbatch process).
            exports = [f"CONFIG_FILE={config_file}"] if config_file else []
            orig_id = os.environ.get("TIGER_ORIGINAL_JOB_ID", "")
            if orig_id:
                exports.append(f"TIGER_ORIGINAL_JOB_ID={orig_id}")
            exports.append(f"TIGER_JOB_NAME={job_name}")
            if wandb_run_id:
                exports.append(f"TIGER_WANDB_RUN_ID={wandb_run_id}")

            cmd = ["sbatch", f"--job-name={job_name}"]
            if nodelist:
                cmd.append(f"--nodelist={nodelist}")
            cmd.append(f"--export=ALL,{','.join(exports)}")
            cmd.append(self.resubmit_script)

            print(f"[RESUBMIT] Command: {' '.join(cmd)}", flush=True)
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())
            if result.returncode == 0:
                job_id = result.stdout.strip().split()[-1]
                print(f"[RESUBMIT] Submitted continuation job: {job_id} (via {self.resubmit_script})", flush=True)
                # Refresh training plot now so the chart reflects the chain
                # progress before the next continuation finishes. Best-effort:
                # log errors but never fail training because of plotting.
                try:
                    plot_path = os.path.join(os.getcwd(), "graphs", "plot_training.py")
                    if os.path.isfile(plot_path):
                        plot_res = subprocess.run(
                            [sys.executable, plot_path],
                            capture_output=True, text=True, cwd=os.getcwd(), timeout=300,
                        )
                        if plot_res.returncode == 0:
                            print("[RESUBMIT] Refreshed training plots.", flush=True)
                        else:
                            print(f"[RESUBMIT] plot_training.py failed: {plot_res.stderr.strip()[:500]}", flush=True)
                except Exception as plot_err:
                    print(f"[RESUBMIT] plot_training.py error: {plot_err}", flush=True)
            else:
                print(f"[RESUBMIT] Failed to resubmit: {result.stderr.strip()}", flush=True)
        except Exception as e:
            print(f"[RESUBMIT] Error: {e}", flush=True)

import wandb
wandb.login()

parser = argparse.ArgumentParser()
parser.add_argument(
    "--conf_dir",
    default="local/conf.yml",
    help="Full path to save best validation model",
)

def main(config):
    seed = config["training"].get("seed")
    if seed is not None:
        pl.seed_everything(seed, workers=True)
        print_only(f"Seed set to {seed}")

    print_only(
        "Instantiating datamodule <{}>".format(config["datamodule"]["data_name"])
    )
    datamodule: object = getattr(look2hear.datas, config["datamodule"]["data_name"])(
        **config["datamodule"]["data_config"]
    )
    datamodule.setup()

    train_loader, val_loader, test_loader = datamodule.make_loader
    
    # Define model and optimizer
    print_only(
        "Instantiating AudioNet <{}>".format(config["audionet"]["audionet_name"])
    )
    model = getattr(look2hear.models, config["audionet"]["audionet_name"])(
        sample_rate=config["datamodule"]["data_config"]["sample_rate"],
        **config["audionet"]["audionet_config"],
    )
    # Enable gradient checkpointing on non-studentkillable partitions (smaller GPUs)
    partition = os.environ.get("SLURM_JOB_PARTITION", "")
    if partition and "studentkillable" not in partition and hasattr(model, 'separator'):
        model.separator.gradient_checkpointing = True
        print_only(f"[INFO] Gradient checkpointing enabled (partition={partition})")

    print_only("Instantiating Optimizer <{}>".format(config["optimizer"]["optim_name"]))
    optimizer = make_optimizer(model.parameters(), **config["optimizer"])

    # Define scheduler
    scheduler = None
    if config["scheduler"]["sche_name"]:
        print_only(
            "Instantiating Scheduler <{}>".format(config["scheduler"]["sche_name"])
        )
        if config["scheduler"]["sche_name"] != "DPTNetScheduler":
            scheduler = getattr(torch.optim.lr_scheduler, config["scheduler"]["sche_name"])(
                optimizer=optimizer, **config["scheduler"]["sche_config"]
            )
        else:
            scheduler = {
                "scheduler": getattr(look2hear.system.schedulers, config["scheduler"]["sche_name"])(
                    optimizer, len(train_loader) // config["datamodule"]["data_config"]["batch_size"], 64
                ),
                "interval": "step",
            }

    # Append SLURM job ID to exp_name for unique checkpoint dirs per run.
    # TIGER_ORIGINAL_JOB_ID persists across auto-resubmits so the checkpoint
    # dir stays the same when training resumes in a new SLURM job.
    slurm_job_id = (os.environ.get("TIGER_ORIGINAL_JOB_ID")
                    or os.environ.get("SLURM_JOB_ID_SAVED")
                    or os.environ.get("SLURM_JOB_ID"))
    if slurm_job_id:
        config["exp"]["exp_name"] = f"{config['exp']['exp_name']}-{slurm_job_id}"

    # Just after instantiating, save the args. Easy loading in the future.
    config["main_args"]["exp_dir"] = os.path.join(
        os.getcwd(), "Experiments", "checkpoint", config["exp"]["exp_name"]
    )
    exp_dir = config["main_args"]["exp_dir"]
    os.makedirs(exp_dir, exist_ok=True)
    conf_path = os.path.join(exp_dir, "conf.yml")
    with open(conf_path, "w") as outfile:
        yaml.safe_dump(config, outfile)

    # Define Loss function.
    print_only(
        "Instantiating Loss, Train <{}>, Val <{}>".format(
            config["loss"]["train"]["sdr_type"], config["loss"]["val"]["sdr_type"]
        )
    )
    loss_func = {
        "train": getattr(look2hear.losses, config["loss"]["train"]["loss_func"])(
            getattr(look2hear.losses, config["loss"]["train"]["sdr_type"]),
            **config["loss"]["train"]["config"],
        ),
        "val": getattr(look2hear.losses, config["loss"]["val"]["loss_func"])(
            getattr(look2hear.losses, config["loss"]["val"]["sdr_type"]),
            **config["loss"]["val"]["config"],
        ),
    }

    print_only("Instantiating System <{}>".format(config["training"]["system"]))
    system = getattr(look2hear.system, config["training"]["system"])(
        audio_model=model,
        loss_func=loss_func,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        scheduler=scheduler,
        config=config,
    )

    # Define callbacks
    print_only("Instantiating ModelCheckpoint")
    callbacks = []
    checkpoint_dir = os.path.join(exp_dir)
    checkpoint = ModelCheckpoint(
        checkpoint_dir,
        filename="{epoch}",
        monitor="val_loss/dataloader_idx_0",
        mode="min",
        save_top_k=5,
        verbose=True,
        save_last=True,
    )
    callbacks.append(checkpoint)

    if config["training"]["early_stop"]:
        print_only("Instantiating EarlyStopping")
        callbacks.append(EarlyStopping(**config["training"]["early_stop"]))
    callbacks.append(SimpleProgressCallback(log_every_n_steps=50))
    if _TIME_LIMIT_SECONDS > 0:
        callbacks.append(TimeLimitCallback(
            time_limit_secs=_TIME_LIMIT_SECONDS,
            resubmit_script="train.slurm",
        ))

    # Don't ask GPU if they are not available.
    # Use "auto" so each torchrun rank picks its own GPU via LOCAL_RANK
    gpus = "auto" if torch.cuda.is_available() else None
    distributed_backend = "cuda" if torch.cuda.is_available() else None

    # default logger used by trainer
    logger_dir = os.path.join(os.getcwd(), "Experiments", "tensorboard_logs")
    os.makedirs(os.path.join(logger_dir, config["exp"]["exp_name"]), exist_ok=True)
    # W&B run continuation: reuse the same run ID across auto-resubmits
    wandb_run_id = os.environ.get("TIGER_WANDB_RUN_ID", "")
    wandb_kwargs = {}
    if wandb_run_id:
        wandb_kwargs["id"] = wandb_run_id
        wandb_kwargs["resume"] = "must"
        print_only(f"[W&B] Resuming run: {wandb_run_id}")
    comet_logger = WandbLogger(
            name=config["exp"]["exp_name"],
            save_dir=os.path.join(logger_dir, config["exp"]["exp_name"]),
            project=os.environ.get("WANDB_PROJECT", "tiger-plus"),
            entity=os.environ.get("WANDB_ENTITY", None),
            **wandb_kwargs,
    )
    # Store W&B run ID for auto-resubmit continuation
    if not wandb_run_id and hasattr(comet_logger, 'experiment'):
        os.environ["TIGER_WANDB_RUN_ID"] = comet_logger.experiment.id

    # Use DDP only when multiple GPUs are visible; single-GPU avoids NCCL init issues
    n_visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_visible_gpus > 1:
        strategy = DDPStrategy(find_unused_parameters=True)
    else:
        strategy = "auto"

    trainer = pl.Trainer(
        max_epochs=config["training"]["epochs"],
        callbacks=callbacks,
        default_root_dir=exp_dir,
        devices=gpus,
        accelerator=distributed_backend,
        strategy=strategy,
        limit_train_batches=1.0,  # Useful for fast experiment
        gradient_clip_val=5.0,
        logger=comet_logger,
        sync_batchnorm=True,
        enable_progress_bar=False,
        check_val_every_n_epoch=config["training"].get("check_val_every_n_epoch", 1),
    )
    # Resume from last checkpoint if available
    ckpt_path = None
    last_ckpt = os.path.join(exp_dir, "last.ckpt")
    if os.path.isfile(last_ckpt):
        ckpt_path = last_ckpt
        print_only(f"Resuming from checkpoint: {last_ckpt}")
    else:
        print_only("Starting training from scratch (no checkpoint found)")

    trainer.fit(system, ckpt_path=ckpt_path)
    print_only("Finished Training")

    # Save training metadata (peak GPU memory, etc.)
    if torch.cuda.is_available():
        peak_mem_bytes = torch.cuda.max_memory_allocated()
        peak_mem_gb = round(peak_mem_bytes / (1024**3), 2)
        print_only(f"[INFO] peak_gpu_mem={peak_mem_gb} GB")
        meta_path = os.path.join(exp_dir, "train_metadata.json")
        try:
            import json as _json
            _json.dump({"peak_gpu_mem_gb": peak_mem_gb}, open(meta_path, "w"))
        except Exception:
            pass
    best_k = {k: v.item() for k, v in checkpoint.best_k_models.items()}
    with open(os.path.join(exp_dir, "best_k_models.json"), "w") as f:
        json.dump(best_k, f, indent=0)

    state_dict = torch.load(checkpoint.best_model_path)
    system.load_state_dict(state_dict=state_dict["state_dict"])
    system.cpu()

    to_save = system.audio_model.serialize()
    torch.save(to_save, os.path.join(exp_dir, "best_model.pth"))

    # Auto-evaluate best model on test set and log to W&B
    from run_eval_after_train import run as run_eval
    run_eval(config)


if __name__ == "__main__":
    import yaml
    from pprint import pprint
    from look2hear.utils.parser_utils import (
        prepare_parser_from_dict,
        parse_args_as_dict,
    )

    args = parser.parse_args()
    with open(args.conf_dir) as f:
        def_conf = yaml.safe_load(f)
    parser = prepare_parser_from_dict(def_conf, parser=parser)

    arg_dic, plain_args = parse_args_as_dict(parser, return_plain_args=True)
    # pprint(arg_dic)
    main(arg_dic)
