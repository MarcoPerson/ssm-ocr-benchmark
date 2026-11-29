#  Copyright Université de Rouen Normandie (1), INSA Rouen (2),
#  tutelles du laboratoire LITIS (1 et 2)
#  contributors :
#  - Denis Coquenet
#
#
#  This software is a computer program written in XXX whose purpose is XXX.
#
#  This software is governed by the CeCILL-C license under French law and
#  abiding by the rules of distribution of free software.  You can  use,
#  modify and/ or redistribute the software under the terms of the CeCILL-C
#  license as circulated by CEA, CNRS and INRIA at the following URL
#  "http://www.cecill.info".
#
#  As a counterpart to the access to the source code and  rights to copy,
#  modify and redistribute granted by the license, users are provided only
#  with a limited warranty  and the software's author,  the holder of the
#  economic rights,  and the successive licensors  have only  limited
#  liability.
#
#  In this respect, the user's attention is drawn to the risks associated
#  with loading,  using,  modifying and/or developing or reproducing the
#  software by the user in light of its specific status of free software,
#  that may mean  that it is complicated to manipulate,  and  that  also
#  therefore means  that it is reserved for developers  and  experienced
#  professionals having in-depth computer knowledge. Users are therefore
#  encouraged to load and test the software's suitability as regards their
#  requirements in conditions enabling the security of their systems and/or
#  data to be ensured and,  more generally, to use and operate it in the
#  same conditions as regards security.
#
#  The fact that you are presently reading this means that you have had
#  knowledge of the CeCILL-C license and that you accept its terms.

import torch
import os
import sys
import copy
import json
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from time import time
from torch.cuda.amp import GradScaler
from core.metric_manager import MetricManager
from core.scheduler import DropoutScheduler
from datetime import date, datetime


class _NoWandb:
    """Stand-in used when Weights & Biases is disabled: every call is a no-op."""

    def __init__(self):
        self.summary = dict()

    def log(self, *args, **kwargs):
        pass

    def finish(self):
        pass


class GenericTrainingManager:

    def __init__(self, params):
        self.type = None
        self.is_master = False
        self.params = params
        self.dropout_scheduler = None
        self.models = {}
        self.begin_time = None
        self.dataset = None
        self.dataset_name = list(self.params["dataset_params"]["datasets"].values())[0] if "datasets" in self.params["dataset_params"] else None
        self.paths = None
        self.latest_step = 0
        self.latest_epoch = -1
        self.latest_batch = 0
        self.total_batch = 0
        self.grad_acc_step = 0
        self.latest_train_metrics = dict()
        self.latest_valid_metrics = dict()
        self.phase = None
        self.max_mem_usage_by_epoch = list()
        self.losses = list()
        self.lr_values = list()

        self.scaler = None

        self.optimizers = dict()
        self.optimizers_named_params_by_group = dict()
        self.best = None
        self.writer = None
        self.runwandb = None
        self.metric_manager = dict()

        self.init_hardware_config()
        self.init_paths()
        if self.dataset_name is not None:
            self.load_dataset()
        self.params["model_params"]["use_amp"] = self.params["training_params"]["use_amp"]

    def init_wandb(self, project, name, config, **kwargs):
        """
        Weights & Biases logging, enabled with training_params["use_wandb"] (off by default)
        """
        if not self.params["training_params"].get("use_wandb", False):
            return _NoWandb()
        import wandb
        return wandb.init(project=project, name=name, config=config, **kwargs)

    def init_paths(self):
        """
        Create output folders for results and checkpoints
        """
        output_path = self.params["training_params"]["output_folder"]
        os.makedirs(output_path, exist_ok=True)
        checkpoints_path = os.path.join(output_path, "checkpoints")
        os.makedirs(checkpoints_path, exist_ok=True)
        results_path = os.path.join(output_path, "results")
        os.makedirs(results_path, exist_ok=True)

        self.paths = {
            "results": results_path,
            "checkpoints": checkpoints_path,
            "output_folder": output_path
        }

    def load_dataset(self):
        """
        Load datasets, data samplers and data loaders
        """
        self.params["dataset_params"]["batch_size"] = self.params["training_params"]["batch_size"]
        if "valid_batch_size" in self.params["training_params"]:
            self.params["dataset_params"]["valid_batch_size"] = self.params["training_params"]["valid_batch_size"]
        if "test_batch_size" in self.params["training_params"]:
            self.params["dataset_params"]["test_batch_size"] = self.params["training_params"]["test_batch_size"]
        self.params["dataset_params"]["num_gpu"] = self.params["training_params"]["nb_gpu"]
        self.params["dataset_params"]["worker_per_gpu"] = 4 if "worker_per_gpu" not in self.params["dataset_params"] else self.params["dataset_params"]["worker_per_gpu"]
        self.dataset = self.params["dataset_params"]["dataset_manager"](self.params["dataset_params"])
        self.dataset.load_datasets()
        self.dataset.load_dataloaders()

    def init_hardware_config(self):
        # Debug mode
        if self.params["training_params"]["force_cpu"]:
            self.params["training_params"]["use_amp"] = False
        self.manual_seed = 1111 if "manual_seed" not in self.params["training_params"].keys() else \
            self.params["training_params"]["manual_seed"]
        self.is_master = True
        if self.params["training_params"]["force_cpu"]:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.params["model_params"]["device"] = self.device.type
        # Print GPU info
        print("##################")
        print("Available GPUS: {}".format(self.params["training_params"]["nb_gpu"]))
        for i in range(self.params["training_params"]["nb_gpu"]):
            print("Rank {}: {} {}".format(i, torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i)))
        print("##################")
        if self.device.type != "cpu":
            print("Local GPU:")
            print("{} {}".format(torch.cuda.get_device_name(), torch.cuda.get_device_properties(self.device)))
        else:
            print("WORKING ON CPU !\n")
        print("##################")

    def load_model(self, reset_optimizer=False, strict=True):
        """
        Load model weights from scratch or from checkpoints
        """
        # Instantiate Model
        for model_name in self.params["model_params"]["models"].keys():
            self.models[model_name] = self.params["model_params"]["models"][model_name](self.params["model_params"])
            self.models[model_name].to(self.device)  # To GPU or CPU

        # Curriculum dropout
        if "dropout_scheduler" in self.params["model_params"]:
            func = self.params["model_params"]["dropout_scheduler"]["function"]
            T = self.params["model_params"]["dropout_scheduler"]["T"]
            self.dropout_scheduler = DropoutScheduler(self.models, func, T)

        self.scaler = GradScaler(enabled=self.params["training_params"]["use_amp"])

        # Check if checkpoint exists
        checkpoint = self.get_checkpoint()
        if checkpoint is not None:
            self.load_existing_model(checkpoint, strict=strict)
        else:
            self.init_new_model()

        if (self.params["training_params"].get("load_optimizers", True)):
            self.load_optimizers(checkpoint, reset_optimizer=reset_optimizer)
        else:
            self.load_optimizers(None, reset_optimizer=reset_optimizer)


        if self.is_master:
            print("LOADED EPOCH: {}\n".format(self.latest_epoch), flush=True)
        
    def get_checkpoint(self):
        """
        Seek if checkpoint exist, return None otherwise.
        training_params["checkpoint_path"], when set, loads that exact file.
        """
        if self.params["training_params"].get("checkpoint_path"):
            return torch.load(self.params["training_params"]["checkpoint_path"], map_location=self.device, weights_only=False)
        if self.params["training_params"]["load_epoch"] in ("best", "last"):
            for filename in os.listdir(self.paths["checkpoints"]):
                if self.params["training_params"]["load_epoch"] in filename:
                    return torch.load(os.path.join(self.paths["checkpoints"], filename), map_location=self.device, weights_only=False)
        return None

    def load_existing_model(self, checkpoint, strict=True):
        """
        Load information and weights from previous training
        """
        print(f"[DEBUG] Loading checkpoint from epoch {checkpoint['epoch']}, step {checkpoint.get('step', 'N/A')}")
        
        self.latest_epoch = checkpoint["epoch"]
        if "step" in checkpoint:
            self.latest_step = checkpoint["step"]
        if self.params["training_params"].get("load_best_from_checkpoint", True):
            self.best = checkpoint["best"]
        
        # Load scaler state with debugging
        if "scaler_state_dict" in checkpoint:
            old_scale = self.scaler.get_scale()
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
            new_scale = self.scaler.get_scale()
            print(f"[DEBUG] Scaler scale: {old_scale} -> {new_scale}")
        
        # Load model weights from past training
        for model_name in self.models.keys():
            print(f"[DEBUG] Loading weights for model: {model_name}")
            self.models[model_name].load_state_dict(checkpoint["{}_state_dict".format(model_name)], strict=strict)

    def init_new_model(self):
        """
        Initialize model
        """
        # Specific weights initialization if exists
        for model_name in self.models.keys():
            try:
                self.models[model_name].init_weights()
            except:
                pass

        # Handle transfer learning instructions
        if self.params["model_params"]["transfer_learning"]:
            # Iterates over models
            for model_name in self.params["model_params"]["transfer_learning"].keys():
                state_dict_name, path, learnable, strict = self.params["model_params"]["transfer_learning"][model_name]
                # Loading pretrained weights file
                checkpoint = torch.load(path, map_location=self.device, weights_only=False)
                try:
                    # Load pretrained weights for model
                    self.models[model_name].load_state_dict(checkpoint["{}_state_dict".format(state_dict_name)], strict=strict)
                    print("transfered weights for {}".format(state_dict_name), flush=True)
                except RuntimeError as e:
                    print(e, flush=True)
                    # if error, try to load each parts of the model (useful if only few layers are different)
                    for key in checkpoint["{}_state_dict".format(state_dict_name)].keys():
                        try:
                            # for pre-training of decision layer
                            if "end_conv" in key and "transfered_charset" in self.params["model_params"]:
                                self.adapt_decision_layer_to_old_charset(model_name, key, checkpoint, state_dict_name)
                            else:
                                self.models[model_name].load_state_dict(
                                    {key: checkpoint["{}_state_dict".format(state_dict_name)][key]}, strict=False)
                        except RuntimeError as e:
                            ## exception when adding linebreak token from pretraining
                                print(e, flush=True)
                # Set parameters no trainable
                if not learnable:
                    self.set_model_learnable(self.models[model_name], False)


    def load_optimizers(self, checkpoint, reset_optimizer=False):
        """
        Load the optimizer of each model - MUST be called AFTER loading model weights
        """
        for model_name in self.models.keys():
            print(f"[DEBUG] Setting up optimizer for model: {model_name}")
            
            new_params = dict()
            if checkpoint and "optimizers_named_params" in checkpoint:
                # Use the corrected key name from save_model
                saved_params = checkpoint["optimizers_named_params"].get(model_name, [dict()])
                self.optimizers_named_params_by_group[model_name] = saved_params
                
                # for progressively growing models
                for name, param in self.models[model_name].named_parameters():
                    existing = False
                    for gr in self.optimizers_named_params_by_group[model_name]:
                        if name in gr:
                            gr[name] = param  # Update with current parameter reference
                            existing = True
                            break
                    if not existing:
                        new_params.update({name: param})
            else:
                # Fresh start
                self.optimizers_named_params_by_group[model_name] = [dict(), ]
                self.optimizers_named_params_by_group[model_name][0].update(self.models[model_name].named_parameters())

            # Instantiate optimizer with current parameter references
            self.reset_optimizer(model_name)

            # Load optimizer state from past training - CRITICAL: Do this AFTER model weights are loaded
            if checkpoint and not reset_optimizer:
                optimizer_state_key = "optimizer_{}_state_dict".format(model_name)
                if optimizer_state_key in checkpoint:
                    print(f"[DEBUG] Loading optimizer state for {model_name}")
                    
                    # Check before loading
                    state_before = self.optimizers[model_name].state_dict()
                    num_params_before = len([p for group in self.optimizers[model_name].param_groups for p in group['params']])
                    print(f"[DEBUG] Parameters before: {num_params_before}")
                    print(f"[DEBUG] State entries before: {len(state_before.get('state', {}))}")
                    
                    try:
                        self.optimizers[model_name].load_state_dict(checkpoint[optimizer_state_key])
                        
                        # Check after loading
                        state_after = self.optimizers[model_name].state_dict()
                        num_params_after = len([p for group in self.optimizers[model_name].param_groups for p in group['params']])
                        print(f"[DEBUG] Parameters after: {num_params_after}")
                        print(f"[DEBUG] State entries after: {len(state_after.get('state', {}))}")
                        
                        # Check if momentum buffers exist
                        momentum_count = 0
                        for param_state in state_after.get('state', {}).values():
                            if 'exp_avg' in param_state and 'exp_avg_sq' in param_state:
                                momentum_count += 1
                                # Check first momentum buffer magnitude
                                if momentum_count == 1:
                                    avg_mag = param_state['exp_avg'].abs().mean().item()
                                    avg_sq_mag = param_state['exp_avg_sq'].abs().mean().item()
                                    print(f"[DEBUG] First momentum buffer - exp_avg: {avg_mag:.6f}, exp_avg_sq: {avg_sq_mag:.6f}")
                        
                        print(f"[DEBUG] Loaded momentum buffers for {momentum_count} parameters")
                        
                        if momentum_count != num_params_after:
                            print(f"[WARNING] Momentum buffer count mismatch! Expected {num_params_after}, got {momentum_count}")
                        
                    except Exception as e:
                        print(f"[ERROR] Failed to load optimizer state: {e}")
                        print(f"[INFO] Using fresh optimizer state")

            # for progressively growing models, keeping learning rate
            if checkpoint and new_params:
                print(f"[DEBUG] Adding new parameter group for {model_name}: {len(new_params)} params")
                self.optimizers_named_params_by_group[model_name].append(new_params)
                self.optimizers[model_name].add_param_group({"params": list(new_params.values())})



    def save_model(self, epoch, name, keep_weights=False):
        """
        Save model weights and optimizer state
        """
                    
        if not self.is_master:
            return
        to_del = []
        for filename in os.listdir(self.paths["checkpoints"]):
            if name in filename:
                to_del.append(os.path.join(self.paths["checkpoints"], filename))
        path = os.path.join(self.paths["checkpoints"], "{}_{}.pt".format(name, epoch))
        content = {
            'optimizers_named_params': self.optimizers_named_params_by_group,
            'epoch': epoch,
            'step': self.latest_step,
            "scaler_state_dict": self.scaler.state_dict(),
            'best': self.best,
            "charset": self.dataset.charset
        }
        for model_name in self.optimizers:
            content['optimizer_{}_state_dict'.format(model_name)] = self.optimizers[model_name].state_dict()
        for model_name in self.models.keys():
            content["{}_state_dict".format(model_name)] = self.models[model_name].state_dict()
        torch.save(content, path)
        if not keep_weights:
            for path_to_del in to_del:
                if path_to_del != path:
                    os.remove(path_to_del)


    def reset_optimizer(self, model_name):
        """
        Reset optimizer learning rate for given model
        """
        params = list(self.optimizers_named_params_by_group[model_name][0].values())
        key = "all" if "all" in self.params["training_params"]["optimizers"] else model_name
        
        print(f"[DEBUG] Creating optimizer for {model_name} with {len(params)} parameters")
        self.optimizers[model_name] = self.params["training_params"]["optimizers"][key]["class"](
            params, **self.params["training_params"]["optimizers"][key]["args"]
        )
        
        # Add additional parameter groups for progressively growing models
        for i in range(1, len(self.optimizers_named_params_by_group[model_name])):
            additional_params = list(self.optimizers_named_params_by_group[model_name][i].values())
            if additional_params:
                print(f"[DEBUG] Adding parameter group {i} with {len(additional_params)} parameters")
                self.optimizers[model_name].add_param_group({"params": additional_params})

    def save_params(self):
        """
        Output text file containing a summary of all hyperparameters chosen for the training
        """
        def compute_nb_params(module):
            return sum([np.prod(p.size()) for p in list(module.parameters())])

        def class_to_str_dict(my_dict):
            for key in my_dict.keys():
                if callable(my_dict[key]):
                    my_dict[key] = my_dict[key].__name__
                elif isinstance(my_dict[key], np.ndarray):
                    my_dict[key] = my_dict[key].tolist()
                elif isinstance(my_dict[key], dict):
                    my_dict[key] = class_to_str_dict(my_dict[key])
            return my_dict

        path = os.path.join(self.paths["results"], "params")
        if os.path.isfile(path):
            return
        params = copy.deepcopy(self.params)
        params = class_to_str_dict(params)
        params["date"] = date.today().strftime("%d/%m/%Y")
        total_params = 0
        for model_name in self.models.keys():
            current_params = compute_nb_params(self.models[model_name])
            params["model_params"]["models"][model_name] = [params["model_params"]["models"][model_name], "{:,}".format(current_params)]
            total_params += current_params
        params["model_params"]["total_params"] = "{:,}".format(total_params)

        params["hardware"] = dict()
        if self.device.type != "cpu":
            for i in range(self.params["training_params"]["nb_gpu"]):
                params["hardware"][str(i)] = "{} {}".format(torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i))
        else:
            params["hardware"]["0"] = "CPU"
        params["software"] = {
            "python_version": sys.version,
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        }
        with open(path, 'w') as f:
            json.dump(params, f, indent=4)

    def backward_loss(self, loss, retain_graph=False):
        
        # for model_name in self.models.keys():
        #     for name, param in self.models[model_name].named_parameters():
        #         if(param.requires_grad == True):
        #             print(name)
                    
        self.scaler.scale(loss).backward(retain_graph=retain_graph)

    def step_optimizers(self, increment_step=True, names=None):
        
        for model_name in self.optimizers:
            if names and model_name not in names:
                continue

            model = self.models[model_name]

            if not any(p.requires_grad for p in model.parameters()):
                continue  # skip models with no trainable params

            if ("gradient_clipping" in self.params["training_params"]
                and "all" in self.params["training_params"]["gradient_clipping"]["models"]):
                
                self.scaler.unscale_(self.optimizers[model_name])
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    self.params["training_params"]["gradient_clipping"]["max"]
                )

            try:
                self.scaler.step(self.optimizers[model_name])
            except Exception as e:
                print(f"[⚠] Optimizer step failed for {model_name}: {e}")

        self.scaler.update()
        self.latest_step += 1

    def zero_optimizers(self, set_to_none=True):
        for model_name in self.optimizers:
            self.zero_optimizer(model_name, set_to_none)

    def zero_optimizer(self, model_name, set_to_none=True):
        self.optimizers[model_name].zero_grad(set_to_none=set_to_none)

    def train(self):
        """
        Main training loop
        """
        # init tensorboard file and output param summary file
        if self.is_master:
            self.writer = SummaryWriter(self.paths["results"])

            # Build informative run name with dataset and mamba configs
            # Extract dataset_name from datasets dict keys and dataset_level from path
            dataset_name = list(self.params["dataset_params"]["datasets"].keys())[0]
            dataset_path = self.params["dataset_params"]["datasets"][dataset_name]
            # Parse dataset_level from the dataset folder name, e.g. "data/formatted/bnl_lines_antiqua"
            dataset_level = dataset_path.split('_', 1)[-1].split('/')[0] if '_' in dataset_path else ""
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            mamba_cfg = self.params["model_params"].get("mamba_config", {})
            experiment = self.params["training_params"].get("experiment_name", f"{dataset_name}_{dataset_level}")
            run_name = f"{experiment}_{timestamp}"
            config = {
                'dataset': dataset_name,
                'batch_size': self.params['training_params'].get('batch_size', 'N/A'),
                'lr': list(self.params['training_params']['optimizers'].values())[0]['args'].get('lr', 'N/A'),
                'max_epochs': self.params['training_params'].get('max_nb_epochs', 'N/A'),
                'd_model': mamba_cfg.get('d_model', 'N/A'),
                'n_layer': mamba_cfg.get('n_layer', 'N/A'),
                'd_state': mamba_cfg.get('ssm_cfg', {}).get('d_state', 'N/A'),
                'expand': mamba_cfg.get('ssm_cfg', {}).get('expand', 'N/A'),
                'dropout': self.params['model_params'].get('dropout', 'N/A'),
            }

            self.runwandb = self.init_wandb(
                project=self.params["training_params"].get("wandb_project", "ssm-ocr-benchmark"),
                name=run_name,
                config=config,
                dir=self.params["training_params"]["output_folder"]
            )

            self.save_params()
        # init variables
        self.begin_time = time()
        focus_metric_name = self.params["training_params"]["focus_metric"]
        nb_epochs = self.params["training_params"]["max_nb_epochs"]
        interval_save_weights = self.params["training_params"]["interval_save_weights"]
        metric_names = self.params["training_params"]["train_metrics"]

        display_values = None
        # perform epochs
        for num_epoch in range(self.latest_epoch+1, nb_epochs):
            self.phase = "train"
            # Check maximum training time stop condition
            if self.params["training_params"]["max_training_time"] and time() - self.begin_time > self.params["training_params"]["max_training_time"]:
                break
            # set models trainable
            for model_name in self.models.keys():
                self.models[model_name].train()
            self.latest_epoch = num_epoch
            # init epoch metrics values
            self.metric_manager["train"] = MetricManager(metric_names=metric_names)

            with tqdm(total=len(self.dataset.train_loader.dataset)) as pbar:
                pbar.set_description("EPOCH {}/{}".format(num_epoch, nb_epochs))
                # iterates over mini-batch data
                for ind_batch, batch_data in enumerate(self.dataset.train_loader):
                    self.latest_batch = ind_batch + 1
                    self.total_batch += 1
                    # train on batch data and compute metrics
                    batch_values = self.train_batch(batch_data, metric_names)
                    batch_metrics = self.metric_manager["train"].compute_metrics(batch_values, metric_names)
                    batch_metrics["names"] = batch_data["names"]
                    batch_metrics["ids"] = batch_data["ids"]

                    # Update dropout scheduler if used
                    if self.dropout_scheduler:
                        self.dropout_scheduler.step(len(batch_metrics["names"]))
                        self.dropout_scheduler.update_dropout_rate()

                    # Add batch metrics values to epoch metrics values
                    self.metric_manager["train"].update_metrics(batch_metrics)
                    display_values = self.metric_manager["train"].get_display_values()
                    pbar.set_postfix(values=str(display_values))
                    pbar.update(len(batch_data["names"]))

            # log metrics in tensorboard file
            if self.is_master:
                for key in display_values.keys():
                    self.writer.add_scalar('{}_{}'.format(self.params["dataset_params"]["train"]["name"], key), display_values[key], num_epoch)
                    self.runwandb.log({"{}_{}".format(self.params["dataset_params"]["train"]["name"], key): display_values[key]}, step=num_epoch)

            self.latest_train_metrics = display_values

            # evaluate and compute metrics for valid sets
            if self.params["training_params"]["eval_on_valid"] and num_epoch % self.params["training_params"]["eval_on_valid_interval"] == 0:
                for valid_set_name in self.dataset.valid_loaders.keys():
                    # evaluate set and compute metrics
                    eval_values = self.evaluate(valid_set_name)
                    self.latest_valid_metrics = eval_values
                    # log valid metrics in tensorboard file
                    if self.is_master:
                        for key in eval_values.keys():
                            self.writer.add_scalar('{}_{}'.format(valid_set_name, key), eval_values[key], num_epoch)
                            self.runwandb.log({"{}_{}".format(valid_set_name, key): eval_values[key]}, step=num_epoch)
                        if valid_set_name == self.params["training_params"]["set_name_focus_metric"] and (self.best is None or \
                                (eval_values[focus_metric_name] <= self.best and self.params["training_params"]["expected_metric_value"] == "low") or\
                                (eval_values[focus_metric_name] >= self.best and self.params["training_params"]["expected_metric_value"] == "high")):
                            self.save_model(epoch=num_epoch, name="best")
                            self.best = eval_values[focus_metric_name]

            # save model weights
            if self.is_master:
                self.save_model(epoch=num_epoch, name="last")
                if interval_save_weights and num_epoch % interval_save_weights == 0:
                    self.save_model(epoch=num_epoch, name="weigths", keep_weights=True)
                self.writer.flush()
                # self.runwandb.finish()

    def evaluate(self, set_name, **kwargs):
        """
        Main loop for validation
        """
        self.phase = "eval"
        loader = self.dataset.valid_loaders[set_name]
        # Set models in eval mode
        for model_name in self.models.keys():
            self.models[model_name].eval()
        metric_names = self.params["training_params"]["eval_metrics"]
        display_values = None

        # initialize epoch metrics
        self.metric_manager[set_name] = MetricManager(metric_names)
        with tqdm(total=len(loader.dataset)) as pbar:
            pbar.set_description("Evaluation E{}".format(self.latest_epoch))
            with torch.no_grad():
                # iterate over batch data
                for ind_batch, batch_data in enumerate(loader):
                    self.latest_batch = ind_batch + 1
                    # eval batch data and compute metrics
                    batch_values = self.evaluate_batch(batch_data, metric_names)
                    batch_metrics = self.metric_manager[set_name].compute_metrics(batch_values, metric_names)
                    batch_metrics["names"] = batch_data["names"]
                    batch_metrics["ids"] = batch_data["ids"]
                    # add batch metrics to epoch metrics
                    self.metric_manager[set_name].update_metrics(batch_metrics)
                    display_values = self.metric_manager[set_name].get_display_values()

                    pbar.set_postfix(values=str(display_values))
                    pbar.update(len(batch_data["names"]))
        return display_values

    def predict(self, custom_name, sets_list, metric_names, output=False):
        """
        Main loop for evaluation with optional dataset-level CER analysis

        Args:
            custom_name: Name for this prediction run
            sets_list: List of dataset splits to evaluate
            metric_names: Metrics to compute
            output: Whether to output results
        """
        self.phase = "predict"
        metric_names = metric_names.copy()
        self.dataset.generate_test_loader(custom_name, sets_list)
        loader = self.dataset.test_loaders[custom_name]

        # Initialize wandb for inference tracking if master process
        runwandb_predict = None
        if self.is_master:
            wandb_config = {
                "custom_name": custom_name,
                "dataset": self.dataset_name,
                "sets": sets_list,
                "batch_size": self.params["training_params"].get("test_batch_size", 1),
                "model": self.params["training_params"]["output_folder"],
                "epoch": self.latest_epoch,
            }
            runwandb_predict = self.init_wandb(
                project=self.params["training_params"].get("wandb_project_predict", "ssm-ocr-benchmark-inference"),
                name=f"{self.params['training_params'].get('experiment_name', 'run')}_{custom_name}_epoch_{self.latest_epoch}",
                config=wandb_config,
                reinit=True
            )

        # Set models in eval mode
        for model_name in self.models.keys():
            self.models[model_name].eval()

        # Initialize epoch metrics
        self.metric_manager[custom_name] = MetricManager(metric_names)

        # Initialize inference tracking metrics
        inference_metrics = {
            'total_images': 0,
            'total_time': 0,
            'total_inference_time': 0,
            'batch_times': [],
            'batch_inference_times': [],
            'memory_usage': [],
        }
        
        with tqdm(total=len(loader.dataset)) as pbar:
            pbar.set_description("Prediction")
            with torch.no_grad():
                for ind_batch, batch_data in enumerate(loader):
                    # iterates over batch data
                    self.latest_batch = ind_batch + 1
                    batch_size = len(batch_data["names"])

                    # Track memory before inference
                    if self.device.type != "cpu":
                        torch.cuda.reset_peak_memory_stats(self.device)
                        mem_before = torch.cuda.memory_allocated(self.device) / 1024**2  # MB

                    # Track batch processing time
                    batch_start_time = time()

                    # Track pure inference time
                    inference_start_time = time()

                    # eval batch data and compute metrics
                    batch_values = self.evaluate_batch(batch_data, metric_names)

                    inference_time = time() - inference_start_time

                    batch_metrics = self.metric_manager[custom_name].compute_metrics(batch_values, metric_names)
                    batch_metrics["names"] = batch_data["names"]
                    batch_metrics["ids"] = batch_data["ids"]

                    # add batch metrics to epoch metrics
                    self.metric_manager[custom_name].update_metrics(batch_metrics)
                    display_values = self.metric_manager[custom_name].get_display_values()

                    # Track batch processing time
                    batch_time = time() - batch_start_time

                    # Track memory after inference
                    if self.device.type != "cpu":
                        mem_after = torch.cuda.memory_allocated(self.device) / 1024**2  # MB
                        mem_peak = torch.cuda.max_memory_allocated(self.device) / 1024**2  # MB
                        mem_used = mem_peak - mem_before
                    else:
                        mem_peak = 0
                        mem_used = 0

                    # Update inference metrics
                    inference_metrics['total_images'] += batch_size
                    inference_metrics['total_time'] += batch_time
                    inference_metrics['total_inference_time'] += inference_time
                    inference_metrics['batch_times'].append(batch_time)
                    inference_metrics['batch_inference_times'].append(inference_time)
                    inference_metrics['memory_usage'].append(mem_peak)

                    # Log batch-level metrics to wandb
                    if self.is_master and runwandb_predict:
                        batch_log = {
                            'batch_idx': ind_batch,
                            'batch_size': batch_size,
                            'batch_time_sec': batch_time,
                            'batch_inference_time_sec': inference_time,
                            'latency_per_image_sec': batch_time / batch_size,
                            'inference_latency_per_image_sec': inference_time / batch_size,
                            'throughput_imgs_per_sec': batch_size / batch_time,
                            'memory_peak_mb': mem_peak,
                            'memory_used_mb': mem_used,
                        }

                        # Add CER/WER if available
                        if 'cer' in display_values:
                            batch_log['cer'] = display_values['cer']
                        if 'wer' in display_values:
                            batch_log['wer'] = display_values['wer']

                        runwandb_predict.log(batch_log, step=ind_batch)

                    pbar.set_postfix(values=str(display_values))
                    pbar.update(len(batch_data["names"]))

        self.dataset.remove_test_dataset(custom_name)

        # Log summary metrics to wandb
        if self.is_master and runwandb_predict:
            avg_batch_time = np.mean(inference_metrics['batch_times'])
            avg_inference_time = np.mean(inference_metrics['batch_inference_times'])
            avg_memory = np.mean(inference_metrics['memory_usage']) if inference_metrics['memory_usage'] else 0
            max_memory = max(inference_metrics['memory_usage']) if inference_metrics['memory_usage'] else 0
            total_throughput = inference_metrics['total_images'] / inference_metrics['total_time']

            summary_metrics = {
                'total_images': inference_metrics['total_images'],
                'total_time_sec': inference_metrics['total_time'],
                'total_inference_time_sec': inference_metrics['total_inference_time'],
                'avg_batch_time_sec': avg_batch_time,
                'avg_inference_time_sec': avg_inference_time,
                'avg_latency_per_image_sec': avg_batch_time / self.params["training_params"].get("test_batch_size", 1),
                'avg_inference_latency_per_image_sec': avg_inference_time / self.params["training_params"].get("test_batch_size", 1),
                'overall_throughput_imgs_per_sec': total_throughput,
                'avg_memory_usage_mb': avg_memory,
                'peak_memory_usage_mb': max_memory,
            }

            # Add final CER/WER
            final_metrics = self.metric_manager[custom_name].get_display_values()
            if 'cer' in final_metrics:
                summary_metrics['final_cer'] = final_metrics['cer']
            if 'wer' in final_metrics:
                summary_metrics['final_wer'] = final_metrics['wer']

            runwandb_predict.log(summary_metrics)

            # Log as summary as well for easy access
            for key, value in summary_metrics.items():
                runwandb_predict.summary[key] = value

            print("\n" + "="*70)
            print("INFERENCE METRICS SUMMARY")
            print("="*70)
            for key, value in summary_metrics.items():
                print(f"{key}: {value}")
            print("="*70)

        # output metrics values if requested
        if output:
            metrics = self.metric_manager[custom_name].get_display_values(output=True)
            path = os.path.join(self.paths["results"], "predict_{}_{}.txt".format(custom_name, self.latest_epoch))
            with open(path, "w") as f:
                for metric_name in metrics.keys():
                    f.write("{}: {}\n".format(metric_name, metrics[metric_name]))

        # Finish wandb run
        if self.is_master and runwandb_predict:
            runwandb_predict.finish()







    def train_batch(self, batch_data, metric_names):
        raise NotImplementedError

    def evaluate_batch(self, batch_data, metric_names):
        raise NotImplementedError
