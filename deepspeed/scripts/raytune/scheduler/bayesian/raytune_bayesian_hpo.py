import os, re, string, torch, numpy as np, argparse, sys
from datasets import load_dataset
from transformers import (BloomForCausalLM, AutoTokenizer,
                          TrainingArguments, Trainer, DataCollatorForSeq2Seq)
import ray
from ray import tune
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig, RunConfig, CheckpointConfig, report
import ray.train.huggingface.transformers as rhf
from ray.tune.search.bohb import TuneBOHB
from ray.tune.schedulers.hb_bohb import HyperBandForBOHB
from transformers import TrainerCallback
from ray.air.integrations.mlflow import MLflowLoggerCallback
from ray.train import get_context
import mlflow, time

# --- Argument Parser --------------------------------------------------------
parser = argparse.ArgumentParser(description="Ray Tune BOHB for BLOOM fine-tuning")
parser.add_argument("--num_train_epochs", type=int, default=30, help="Number of training epochs")
parser.add_argument("--deepspeed", type=str, default="./config/ds_config.json", help="Path to DeepSpeed config JSON")
parser.add_argument("--lr_lower", type=float, default=5e-6, help="Lower bound for learning rate")
parser.add_argument("--lr_upper", type=float, default=2e-4, help="Upper bound for learning rate")
parser.add_argument("--per_device_bs_choices", nargs="+", type=int, default=[1, 2], help="Batch size choices per device")
parser.add_argument("--wd_choices", nargs="+", type=float, default=[0.0, 0.01], help="Weight decay choices")

args_cli = parser.parse_args()

MODEL_NAME = "bigscience/bloomz-560m"  # Base model


def load_squad():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = load_dataset("squad")
    def preprocess_function(examples):
        tokenizer.padding_side = "right"
        inputs = ["Question: " + q + " Context: " + c + " Answer:"
                  for q, c in zip(examples["question"], examples["context"])]
        answers = [a["text"][0] if len(a["text"]) > 0 else "No Answer" for a in examples["answers"]]
        model_inputs = tokenizer(inputs, truncation=True, padding="max_length", max_length=512)
        labels = tokenizer(answers, truncation=True, padding="max_length", max_length=512)
        labels["input_ids"] = [
            [(token if token != tokenizer.pad_token_id else -100) for token in label]
            for label in labels["input_ids"]
        ]
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    return dataset.map(preprocess_function, batched=True), tokenizer


class TuneReportCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            report(metrics)


# --- Live MLflow (rank-0 worker) --------------------------------------------
# MLflowLoggerCallback (driver) owns one run per trial and logs each Tune report()
# (eval metrics, once per epoch). This streams the Trainer's per-step logs and GPU/CPU
# system metrics from the rank-0 worker into that same run while the trial trains.
# ponytail: not report_to="mlflow": HF re-logs every TrainingArguments field as a param,
# which raises on PBT's mutated lr/bs/wd and opens a second run per trial.
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI")  # read on the driver: worker nodes don't export it
MLFLOW_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT_NAME", "bloom-hpo-bohb")


class MLflowLiveCallback(TrainerCallback):
    run = None

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        mlflow.set_tracking_uri(MLFLOW_URI)
        trial_id = get_context().get_trial_id()
        for _ in range(30):  # driver opens the run at trial start; normally already there
            exp = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)
            runs = exp and mlflow.search_runs([exp.experiment_id], f"tags.trial_name LIKE '%{trial_id}'",
                                              output_format="list")
            if runs:  # driver tags trial_name = "<trainable>_<trial_id>"
                self.run = mlflow.start_run(run_id=runs[0].info.run_id, log_system_metrics=True)
                return
            time.sleep(2)
        print(f"MLflowLiveCallback: no MLflow run for trial {trial_id}, live logging off", file=sys.stderr)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.run and logs:  # train/ prefix: keep off the driver's keys and step axis
            mlflow.log_metrics({f"train/{k}": float(v) for k, v in logs.items()
                                if isinstance(v, (int, float)) and not k.startswith("eval_")},
                               step=state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        if self.run:
            mlflow.end_run()  # stops system metrics; the driver sets the final run status
            self.run = None


def train_loop_per_worker(config):
    ds, tok = load_squad()
    train_ds = ds["train"].shuffle(seed=42).select(range(1000))
    eval_ds = ds["validation"].shuffle(seed=42).select(range(100))
    model = BloomForCausalLM.from_pretrained(MODEL_NAME)
    training_args = TrainingArguments(
        output_dir="checkpoints",
        eval_strategy="epoch",
        save_strategy="no",
        learning_rate=config["lr"],
        per_device_train_batch_size=config["per_device_bs"],
        num_train_epochs=args_cli.num_train_epochs,
        fp16=True,
        weight_decay=config["wd"],
        report_to="none",
        logging_steps=10,  # per-step points for MLflowLiveCallback (default 500)
        deepspeed=args_cli.deepspeed
    )
    collator = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)
    trainer = Trainer(model=model, args=training_args,
                      train_dataset=train_ds, eval_dataset=eval_ds,
                      processing_class=tok, callbacks=[TuneReportCallback(), MLflowLiveCallback()],
                      data_collator=collator)
    trainer = rhf.prepare_trainer(trainer)
    trainer.train()
    eval_results = trainer.evaluate()
    metrics = {"eval_loss": eval_results["eval_loss"]}
    report(metrics)


trainer = TorchTrainer(
    train_loop_per_worker=train_loop_per_worker,
    train_loop_config={"lr": 1e-5, "per_device_bs": 1, "wd": 0.0},
    scaling_config=ScalingConfig(num_workers=2, use_gpu=True,
                                 resources_per_worker={"CPU": 2, "GPU": 1}),
    run_config=RunConfig(name="bloom_fsdp_tune",
                         checkpoint_config=CheckpointConfig(num_to_keep=1))
)

search_alg = TuneBOHB(metric="eval_loss", mode="min")
search_alg = tune.search.ConcurrencyLimiter(search_alg, max_concurrent=8)
bohb_scheduler = HyperBandForBOHB(time_attr="training_iteration",
                                  max_t=args_cli.num_train_epochs,
                                  reduction_factor=4,
                                  metric="eval_loss", mode="min")

tuner = tune.Tuner(
    trainer.as_trainable(),
    run_config=RunConfig(callbacks=[MLflowLoggerCallback(  # One MLflow run per trial, logged from the driver
        tracking_uri=MLFLOW_URI,
        experiment_name=MLFLOW_EXPERIMENT,
        tags={"scheduler": "bohb", "slurm_job_id": os.environ.get("SLURM_JOB_ID", "")},
    )]),
    tune_config=tune.TuneConfig(search_alg=search_alg, scheduler=bohb_scheduler, num_samples=12),
    param_space={
        "train_loop_config": {
            "lr": tune.loguniform(args_cli.lr_lower, args_cli.lr_upper),
            "per_device_bs": tune.choice(args_cli.per_device_bs_choices),
            "wd": tune.choice(args_cli.wd_choices),
        }
    },
)

if __name__ == "__main__":
    print("=== Starting raytune_bayesian.py ===", file=sys.stderr)
    ray.init(address=os.environ["ip_head"],
             _node_ip_address=os.environ["head_node_ip"],
             _redis_password=os.environ["redis_password"])
    result = tuner.fit()
    best_result = result.get_best_result(metric="eval_loss", mode="min")
    print("\nBest Trial Result:")
    print(best_result.metrics)
