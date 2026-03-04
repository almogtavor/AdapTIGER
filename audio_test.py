import os
import random
from typing import Union
import soundfile as sf
import torch
import yaml
import json
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from pprint import pprint
from scipy.io import wavfile
import warnings
import torchaudio
warnings.filterwarnings("ignore")
import look2hear.models
import look2hear.datas
from look2hear.metrics import MetricsTracker
from look2hear.utils import tensors_to_device, RichProgressBarTheme, MyMetricsTextColumn, BatchesProcessedColumn

from rich.progress import (
    BarColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)


parser = argparse.ArgumentParser()
parser.add_argument("--conf_dir",
                    default="local/mixit_conf.yml",
                    help="Full path to save best validation model")


compute_metrics = ["si_sdr", "sdr"]

def main(config):
    metricscolumn = MyMetricsTextColumn(style=RichProgressBarTheme.metrics)
    progress = Progress(
        TextColumn("[bold blue]Testing", justify="right"),
        BarColumn(bar_width=None),
        "•",
        BatchesProcessedColumn(style=RichProgressBarTheme.batch_progress), 
        "•",
        TransferSpeedColumn(),
        "•",
        TimeRemainingColumn(),
        "•",
        metricscolumn
    )
    # import pdb; pdb.set_trace()

    model_path = os.path.join(config["train_conf"]["main_args"]["exp_dir"], "best_model.pth")
    # import pdb; pdb.set_trace()
    # conf["train_conf"]["masknet"].update({"n_src": 2})

    import torch

    ModelCls = getattr(
        look2hear.models,
        config["train_conf"]["audionet"]["audionet_name"]
    )

    model = ModelCls(
        sample_rate=config["train_conf"]["datamodule"]["data_config"]["sample_rate"],
        **config["train_conf"]["audionet"]["audionet_config"],
    )

    state = torch.load(model_path, map_location="cpu")

    if isinstance(state, dict) and "state_dict" in state:
        state_dict = state["state_dict"]
    else:
        state_dict = state

    if any(k.startswith("audio_model.") for k in state_dict.keys()):
        state_dict = {
            k.replace("audio_model.", "", 1): v
            for k, v in state_dict.items()
        }

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model_device = next(model.parameters()).device
    datamodule: object = getattr(look2hear.datas, config["train_conf"]["datamodule"]["data_name"])(
        **config["train_conf"]["datamodule"]["data_config"]
    )
    datamodule.setup()
    _, _ , test_set = datamodule.make_sets
   
    # Randomly choose the indexes of sentences to save.
    ex_save_dir = os.path.join(config["train_conf"]["main_args"]["exp_dir"], "results/")
    os.makedirs(ex_save_dir, exist_ok=True)
    metrics = MetricsTracker(
        save_file=os.path.join(ex_save_dir, "metrics.csv"))
    torch.no_grad().__enter__()
    with torch.no_grad(), progress:
        for idx in progress.track(range(len(test_set))):
            mix, sources, key = tensors_to_device(
                test_set[idx], device=model_device
            )

            est_sources = model(mix[None]).squeeze(0)

            # compute metrics for every sample
            metrics(
                mix=mix,
                clean=sources,
                estimate=est_sources,
                key=key,
            )

            if idx % 50 == 0:
                try:
                    metricscolumn.update(metrics.update())
                except:
                    pass

            # keep your example saving only for idx 825
            if idx == 825:
                save_dir = os.path.join("./result/TIGER", f"idx{idx}")
                for i in range(est_sources.shape[0]):
                    os.makedirs(os.path.join(save_dir, f"s{i+1}"), exist_ok=True)
                    torchaudio.save(
                        os.path.join(save_dir, f"s{i+1}", key.split("/")[-1]),
                        est_sources[i].unsqueeze(0).cpu(),
                        16000,
                    )
                # if idx % 50 == 0:
                #     metricscolumn.update(metrics.update())
    final_results = metrics.final()
    print("Final evaluation results:", final_results)


if __name__ == "__main__":
    args = parser.parse_args()
    arg_dic = dict(vars(args))

    # Load training config
    with open(args.conf_dir, "rb") as f:
        train_conf = yaml.safe_load(f)
    arg_dic["train_conf"] = train_conf
    # print(arg_dic)
    main(arg_dic)
