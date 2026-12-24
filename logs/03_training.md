```python
import os, shutil
os.environ["CC"] = shutil.which("gcc")

from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
import torch, json

model, tokenizer = FastLanguageModel.from_pretrained(
    "unsloth/Qwen3-4B-Instruct-2507", max_seq_length=2048, load_in_4bit=True)

model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)

def to_text(ex):
    return {"text": tokenizer.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False)}

data = load_dataset("json", data_files={"train": "data/train.jsonl", "val": "data/val.jsonl"})
data = data.map(to_text, remove_columns=data["train"].column_names)

lengths = [len(tokenizer(t)["input_ids"]) for t in data["train"]["text"]]
print("Tokens per example: average", sum(lengths) // len(lengths), "| longest", max(lengths))
data["train"] = data["train"].filter(lambda ex: len(tokenizer(ex["text"])["input_ids"]) <= 2048)
print("Training examples kept:", len(data["train"]))
```

    🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.


    /home/meta8/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm
    W1221 15:03:10.994000 1312 site-packages/torch/utils/_pytree.py:630] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.
    W1221 15:03:11.015000 1312 site-packages/torch/utils/_pytree.py:630] <enum 'ScaleCalculationMode'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.


    Unsloth: xformers does not load with torch 2.14.1+cu130, using PyTorch attention (UNSLOTH_ENABLE_LOGGING=1 for the fix).
    🦥 Unsloth Zoo will now patch everything to make training faster!
    ==((====))==  Unsloth 2026.11.13: Fast Qwen3 patching. Transformers: 5.17.0.
       \\   /|    NVIDIA GeForce RTX 3060. Num GPUs = 1. Max memory: 12.0 GB. Platform: Linux.
    O^O/ \_/ \    Torch: 2.14.1+cu130. CUDA: 8.6. CUDA Toolkit: 13.0. Triton: 3.8.0
    \        /    Bfloat16 = TRUE. FA [Xformers = None. FA2 = False]
     "-____-"     Free license: http://github.com/unslothai/unsloth
    Unsloth: Fast downloading is enabled - ignore downloading bars which are red colored!


    Loading weights: 100%|██████████████████████████████████████████████████████████████| 398/398 [00:00<00:00, 486.99it/s]
    Unsloth 2026.11.13 patched 36 layers with 36 QKV layers, 36 O layers and 36 MLP layers.


    Unsloth: compiling each transformer block as one region (Qwen3DecoderLayer).
    Tokens per example: average 894 | longest 2814
    Training examples kept: 672



```python
import time

data["val"] = data["val"].filter(lambda ex: len(tokenizer(ex["text"])["input_ids"]) <= 2048)
print("Validation examples kept:", len(data["val"]))

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=data["train"],
    eval_dataset=data["val"],
    args=SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        per_device_eval_batch_size=2,
        num_train_epochs=2,
        learning_rate=2e-4,
        warmup_steps=5,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        weight_decay=0.01,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=20,
        save_strategy="no",
        seed=42,
        output_dir="outputs/run1",
        report_to="none",
    ),
)

trainer = train_on_responses_only(trainer,
    instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

start = time.time()
trainer.train()
minutes = round((time.time() - start) / 60, 1)

model.save_pretrained("outputs/lora_run1")
tokenizer.save_pretrained("outputs/lora_run1")
os.makedirs("results", exist_ok=True)
json.dump(trainer.state.log_history, open("results/train_log_run1.json", "w"))

print("Training time:", minutes, "minutes")
print("Peak GPU memory:", round(torch.cuda.max_memory_reserved() / 1e9, 1), "GB")
```

    Validation examples kept: 104
    Unsloth: reducing dataset_num_proc 8 -> 6 to fit free memory (~1GB per worker). Set UNSLOTH_DATASET_NUM_PROC to override.
    Unsloth: Packing is on by default: 672 documents -> 309 packed rows. Batch size x gradient accumulation 2 x 4 -> 2 x 2 keeps about 8.7 documents per optimizer step (78 steps per epoch, 84 unpacked). Set packing = False in SFTConfig (or UNSLOTH_DEFAULT_PACKING=0) to turn it off.


    The tokenizer has new PAD/BOS/EOS tokens that differ from the model config and generation config. The model config and generation config were aligned accordingly, being updated with the tokenizer's values. Updated tokens: {'bos_token_id': None}.
    ==((====))==  Unsloth - 2x faster free finetuning | Num GPUs used = 1
       \\   /|    Num examples = 309 | Num Epochs = 2 | Total steps = 156
    O^O/ \_/ \    Batch size per device = 2 | Gradient accumulation steps = 2
    \        /    Data Parallel GPUs = 1 | Total batch size (2 x 2 x 1) = 4
     "-____-"     Trainable parameters = 33,030,144 of 4,055,498,240 (0.81% trained)


    Unsloth: Will smartly offload gradients to save VRAM!
    Unsloth: gradient checkpointing skips the recompute of decoder layers whose activations fit in free VRAM (UNSLOTH_GC_KEEP_LAYERS = 0 turns this off).




    <div>

      <progress value='21' max='156' style='width:300px; height:20px; vertical-align: middle;'></progress>
      [ 21/156 02:27 < 17:25, 0.13 it/s, Epoch 0.26/2]
    </div>
    <table border="1" class="dataframe">
  <thead>
 <tr style="text-align: left;">
      <th>Step</th>
      <th>Training Loss</th>
      <th>Validation Loss</th>
    </tr>
  </thead>
  <tbody>
  </tbody>
</table><p>
    <div>

      <progress value='28' max='52' style='width:300px; height:20px; vertical-align: middle;'></progress>
      [28/52 00:19 < 00:17, 1.41 it/s]
    </div>



    Unsloth: Double buffering enabled (parallel H2D + compute) for backward pass.



    ---------------------------------------------------------------------------

    KeyboardInterrupt                         Traceback (most recent call last)

    Cell In[2], line 36
         32 trainer = train_on_responses_only(trainer,
         33     instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
         34 
         35 start = time.time()
    ---> 36 trainer.train()
         37 minutes = round((time.time() - start) / 60, 1)
         38 
         39 model.save_pretrained("outputs/lora_run1")


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/trainer.py:2797, in _patch_sft_trainer_auto_packing.<locals>.new_init.<locals>._train_with_reset(*train_args, **train_kwargs)
       2795     pass
       2796 try:
    -> 2797     return _orig_train(*train_args, **train_kwargs)
       2798 finally:
       2799     # Inference / saving after training get the memory the NF4 dequant cache held.
       2800     _release_dequant_cache()


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/utils/flash_impl.py:590, in scope_flash_attention_impl_to_train.<locals>.train(*args, **kwargs)
        588     deactivate_flash_attention_impl()
        589 try:
    --> 590     return original(*args, **kwargs)
        591 finally:
        592     if activated is not None:


    File ~/skincare-llm/unsloth_compiled_cache/UnslothSFTTrainer.py:125, in prepare_for_training_mode.<locals>.wrapper(self, *args, **kwargs)
        123 if hasattr(self, 'model') and hasattr(self.model, "for_training"):
        124     self.model.for_training(use_gradient_checkpointing=use_gc)
    --> 125 output = f(self, *args, **kwargs)
        126 # Restore previous mode when possible
        127 if hasattr(self, 'model') and hasattr(self.model, "for_inference"):


    File ~/skincare-llm/unsloth_compiled_cache/UnslothSFTTrainer.py:159, in _unsloth_train_to_wrap.<locals>.instance_train(self, *args, **kwargs)
        157 @functools.wraps(train)
        158 def instance_train(self, *args, **kwargs):
    --> 159     return train(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/optimizers/auto_fit.py:2342, in install_auto_fit_optimizer.<locals>.train_and_record_resume(*args, **kwargs)
       2340 resume = kwargs.get("resume_from_checkpoint", args[0] if args else None)
       2341 trainer.__dict__["_unsloth_resume_from_checkpoint"] = resume
    -> 2342 return train(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fast_grad_params.py:218, in _wrap_trainer.<locals>.wrapped(self, *args, **kwargs)
        215 @functools.wraps(train)
        216 def wrapped(self, *args, **kwargs):
        217     bump()   # every train() rebuilds the tuples once
    --> 218     return train(self, *args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/_layer_major_ga.py:1550, in patch_layer_major_gradient_accumulation.<locals>._train(self, *args, **kwargs)
       1548 _clear_state(self)
       1549 try:
    -> 1550     return train(self, *args, **kwargs)
       1551 finally:
       1552     _clear_state(self)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/kernels/dequant_cache.py:1028, in install_trainer_scope.<locals>.scoped_train(self, *args, **kwargs)
       1025 @functools.wraps(train)
       1026 def scoped_train(self, *args, **kwargs):
       1027     try:
    -> 1028         return train(self, *args, **kwargs)
       1029     finally:
       1030         _end_train()


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/_utils.py:4618, in _trainer_marking_wrapper.<locals>.wrapper(self, *args, **kwargs)
       4614     @functools.wraps(original)
       4615     def wrapper(self, *args, **kwargs):
       4616         if when == "before":
       4617             _mark_trainer_models(self)
    -> 4618         output = original(self, *args, **kwargs)
       4619         if when == "after":
       4620             _mark_trainer_models(self)
       4621         elif when == "result" and isinstance(output, torch.nn.Module):


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/_gc_train_scope.py:133, in patch_trainer_train_gc_scope.<locals>.train(self, *args, **kwargs)
        131         self.add_callback(callback)
        132 try:
    --> 133     return original_train(self, *args, **kwargs)
        134 finally:
        135     if _ACTIVE_TRAINERS:


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/transformers/trainer.py:1520, in Trainer.train(self, resume_from_checkpoint, trial, ignore_keys_for_eval)
       1518 ctx = suppress_progress_bars() if args.push_to_hub else contextlib.nullcontext()
       1519 with ctx:
    -> 1520     return inner_training_loop(
       1521         args=args,
       1522         resume_from_checkpoint=resume_from_checkpoint,
       1523         trial=trial,
       1524         ignore_keys_for_eval=ignore_keys_for_eval,
       1525     )


    File <string>:88, in _fast_inner_training_loop(self, batch_size, args, resume_from_checkpoint, trial, ignore_keys_for_eval)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/transformers/trainer.py:1883, in Trainer._run_epoch(self, model, epoch, train_dataloader, steps_in_epoch, num_update_steps_per_epoch, trial, ignore_keys_for_eval, start_time, resume_from_checkpoint, epochs_trained, steps_trained_in_current_epoch)
       1881     self.state.epoch = epoch + (step + 1) / steps_in_epoch
       1882     self.control = self.callback_handler.on_step_end(self.args, self.state, self.control)
    -> 1883     self._maybe_log_save_evaluate(
       1884         self._tr_loss,
       1885         grad_norm,
       1886         model,
       1887         trial,
       1888         epoch,
       1889         ignore_keys_for_eval,
       1890         start_time,
       1891         learning_rate=learning_rate,
       1892     )
       1893 else:
       1894     self.control = self.callback_handler.on_substep_end(self.args, self.state, self.control)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/transformers/trainer.py:2196, in Trainer._maybe_log_save_evaluate(self, tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time, learning_rate)
       2194 metrics = None
       2195 if self.control.should_evaluate:
    -> 2196     metrics = self._evaluate(trial, ignore_keys_for_eval)
       2197     is_new_best_metric = self._determine_best_metric(metrics=metrics, trial=trial)
       2199     if self.args.save_strategy == SaveStrategy.BEST:


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/transformers/trainer.py:3171, in Trainer._evaluate(self, trial, ignore_keys_for_eval, skip_scheduler)
       3164 def _evaluate(
       3165     self,
       3166     trial: "optuna.Trial | dict[str, Any] | None",
       3167     ignore_keys_for_eval: list[str] | None,
       3168     skip_scheduler: bool = False,
       3169 ) -> dict[str, float]:
       3170     """Run evaluation, report to HP search, and step ReduceLROnPlateau/GreedyLR if needed."""
    -> 3171     metrics = self.evaluate(ignore_keys=ignore_keys_for_eval)
       3172     self._report_to_hp_search(trial, self.state.global_step, metrics)
       3174     # Run delayed LR scheduler now that metrics are populated


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/rl.py:2127, in _wrap_sft_evaluate_cap.<locals>._make.<locals>.wrapped(self, *args, **kwargs)
       2125 capped = _cap_splits(self, stored, cap, drop_unsupervised, packs_late)
       2126 if capped is stored:
    -> 2127     return original(self, *args, **kwargs)
       2128 # Swapped onto the trainer rather than passed down: Trainer.evaluate recurses over a dict of splits by NAME when nothing was passed, and passing the dict makes that an override.
       2129 setattr(self, keyword, capped)


    File ~/skincare-llm/unsloth_compiled_cache/UnslothSFTTrainer.py:2377, in _UnslothSFTTrainer.evaluate(self, eval_dataset, ignore_keys, metric_key_prefix)
       2369 eval_datasets = (
       2370     eval_dataset
       2371     if isinstance(eval_dataset, dict)
       (...)   2374     else {}
       2375 )
       2376 self._reject_skip_prepare_without_labels(eval_datasets, self.data_collator)
    -> 2377 return super().evaluate(
       2378     eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix
       2379 )


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/kernels/dequant_cache.py:1041, in install_trainer_scope.<locals>.uncached.<locals>.run(self, *args, **kwargs)
       1039 _EVALUATING[0] += 1
       1040 try:
    -> 1041     return method(self, *args, **kwargs)
       1042 finally:
       1043     _EVALUATING[0] -= 1


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/transformers/trainer.py:2754, in Trainer.evaluate(self, eval_dataset, ignore_keys, metric_key_prefix)
       2750     eval_dataloader = tpu_spmd_dataloader(eval_dataloader)
       2752 start_time = time.time()
    -> 2754 output = self.evaluation_loop(
       2755     eval_dataloader,
       2756     description="Evaluation",
       2757     # No point gathering the predictions if there are no metrics, otherwise we defer to
       2758     # self.args.prediction_loss_only
       2759     prediction_loss_only=True if self.compute_metrics is None else None,
       2760     ignore_keys=ignore_keys,
       2761     metric_key_prefix=metric_key_prefix,
       2762 )
       2764 total_batch_size = self.args.eval_batch_size * self.args.world_size
       2765 if f"{metric_key_prefix}_model_preparation_time" in output.metrics:


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/rl.py:989, in _wrap_full_eval_keeps_trainable_dtype.<locals>._make.<locals>.wrapped(self, *args, **kwargs)
        980 model = getattr(self, "model", None)
        981 if (
        982     getattr(self, "is_in_train", False)
        983     or not (fp16_full_eval or bf16_full_eval)
       (...)    987     or getattr(self, "is_fsdp_enabled", False)
        988 ):
    --> 989     return original(self, *args, **kwargs)
        990 try:
        991     _place_for_full_eval(model, getattr(train_args, "device", None))


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/rl.py:327, in _patch_loss_only_eval_flush.<locals>.evaluation_loop(self, *args, **kwargs)
        325 train_args.eval_accumulation_steps = None
        326 try:
    --> 327     return original(self, *args, **kwargs)
        328 finally:
        329     train_args.eval_accumulation_steps = saved


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/transformers/trainer.py:2879, in Trainer.evaluation_loop(self, dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix)
       2876         batch_size = observed_batch_size
       2878 # Prediction step
    -> 2879 losses, logits, labels = self.prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
       2880 main_input_name = getattr(self.model, "main_input_name", "input_ids")
       2881 inputs_decode = (
       2882     self._prepare_input(inputs[main_input_name]) if "inputs" in args.include_for_metrics else None
       2883 )


    File ~/skincare-llm/unsloth_compiled_cache/UnslothSFTTrainer.py:2533, in _UnslothSFTTrainer.prediction_step(self, model, inputs, prediction_loss_only, ignore_keys)
       2531     self.compute_loss = capture_compute_loss
       2532 try:
    -> 2533     loss, logits, labels = super().prediction_step(
       2534         model, inputs, prediction_loss_only, ignore_keys = ignore_keys
       2535     )
       2536 finally:
       2537     if relabel:


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/utils/_contextlib.py:124, in context_decorator.<locals>.decorate_context(*args, **kwargs)
        120 @functools.wraps(func)
        121 def decorate_context(*args, **kwargs):
        122     # pyrefly: ignore [bad-context-manager]
        123     with ctx_factory():
    --> 124         return func(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/rl.py:480, in PatchRL.<locals>.unsloth_prediction_step(self, model, inputs, prediction_loss_only, ignore_keys)
        478     except (AttributeError, TypeError):
        479         num_items_in_batch = None
    --> 480     loss, outputs = self.compute_loss(
        481         model,
        482         inputs,
        483         return_outputs = True,
        484         num_items_in_batch = num_items_in_batch,
        485     )
        486 loss = loss.mean().detach()
        488 if isinstance(outputs, dict):


    File ~/skincare-llm/unsloth_compiled_cache/UnslothSFTTrainer.py:2480, in _UnslothSFTTrainer.compute_loss(self, model, inputs, return_outputs, num_items_in_batch)
       2475 try:
       2476     # label_smoothing_factor: the fused CE with smoothing instead of LabelSmoother over the full logits.
       2477     from unsloth.models.fused_label_smoothing import (
       2478         fused_label_smoothing_compute_loss as _fused_label_smoothing,
       2479     )
    -> 2480     outputs = _fused_label_smoothing(
       2481         self,
       2482         model,
       2483         inputs,
       2484         return_outputs,
       2485         num_items_in_batch,
       2486         lambda: _parent_compute_loss(
       2487             model,
       2488             inputs,
       2489             return_outputs = return_outputs,
       2490             num_items_in_batch = num_items_in_batch,
       2491         ),
       2492     )
       2493 finally:
       2494     for _text_config, _old_coef in _aux_restore:


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/fused_label_smoothing.py:259, in fused_label_smoothing_compute_loss(trainer, model, inputs, return_outputs, num_items_in_batch, call)
        257 if reason is not None:
        258     STATS["skip_" + reason] = STATS.get("skip_" + reason, 0) + 1
    --> 259     return call()
        260 original = trainer.label_smoother
        261 labels = inputs["labels"]


    File ~/skincare-llm/unsloth_compiled_cache/UnslothSFTTrainer.py:2486, in _UnslothSFTTrainer.compute_loss.<locals>.<lambda>()
       2475 try:
       2476     # label_smoothing_factor: the fused CE with smoothing instead of LabelSmoother over the full logits.
       2477     from unsloth.models.fused_label_smoothing import (
       2478         fused_label_smoothing_compute_loss as _fused_label_smoothing,
       2479     )
       2480     outputs = _fused_label_smoothing(
       2481         self,
       2482         model,
       2483         inputs,
       2484         return_outputs,
       2485         num_items_in_batch,
    -> 2486         lambda: _parent_compute_loss(
       2487             model,
       2488             inputs,
       2489             return_outputs = return_outputs,
       2490             num_items_in_batch = num_items_in_batch,
       2491         ),
       2492     )
       2493 finally:
       2494     for _text_config, _old_coef in _aux_restore:


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/_utils.py:6401, in _unsloth_pre_compute_loss(self, model, inputs, *args, **kwargs)
       6397         return_outputs = kwargs.get("return_outputs", args[0] if args else False)
       6398         return qat_distill_compute_loss(
       6399             self, model, inputs, num_items_in_batch, return_outputs = return_outputs, config = _qad
       6400         )
    -> 6401     outputs = self._old_compute_loss(model, inputs, *args, **kwargs)
       6402     return outputs


    File <string>:41, in compute_loss(self, model, inputs, return_outputs, num_items_in_batch)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/nn/modules/module.py:1783, in Module._wrapped_call_impl(self, *args, **kwargs)
       1781     return self._compiled_call_impl(*args, **kwargs)  # type: ignore[misc]
       1782 else:
    -> 1783     return self._call_impl(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/nn/modules/module.py:1889, in Module._call_impl(self, *args, **kwargs)
       1886     return inner()
       1888 try:
    -> 1889     return inner()
       1890 except Exception:
       1891     # run always called hooks if they have not already been run
       1892     # For now only forward hooks have the always_call option but perhaps
       1893     # this functionality should be added to full backward hooks as well.
       1894     for hook_id, hook in _global_forward_hooks.items():


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/nn/modules/module.py:1837, in Module._call_impl.<locals>.inner()
       1834     bw_hook = BackwardHook(self, full_backward_hooks, backward_pre_hooks)
       1835     args = bw_hook.setup_input_hook(args)
    -> 1837 result = forward_call(*args, **kwargs)
       1838 if _global_forward_hooks or self._forward_hooks:
       1839     for hook_id, hook in (
       1840         *_global_forward_hooks.items(),
       1841         *self._forward_hooks.items(),
       1842     ):
       1843         # mark that always called hook is run


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/accelerate/utils/operations.py:926, in convert_outputs_to_fp32.<locals>.forward(*args, **kwargs)
        925 def forward(*args, **kwargs):
    --> 926     return model_forward(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/accelerate/utils/operations.py:914, in ConvertOutputsToFp32.__call__(self, *args, **kwargs)
        913 def __call__(self, *args, **kwargs):
    --> 914     return convert_to_fp32(self.model_forward(*args, **kwargs))


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/amp/autocast_mode.py:44, in autocast_decorator.<locals>.decorate_autocast(*args, **kwargs)
         41 @functools.wraps(func)
         42 def decorate_autocast(*args, **kwargs):
         43     with autocast_instance:
    ---> 44         return func(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_compile.py:54, in _disable_dynamo.<locals>.inner(*args, **kwargs)
         51     disable_fn = torch._dynamo.disable(fn, recursive, wrapping=False)
         52     fn.__dynamo_disable = disable_fn  # type: ignore[attr-defined]
    ---> 54 return disable_fn(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_dynamo/eval_frame.py:1548, in DisableContext.__call__.<locals>._fn(*args, **kwargs)
       1540             with fx_traceback.annotate(
       1541                 {
       1542                     "_torchdynamo_disable": True,
       (...)   1545                 }
       1546             ):
       1547                 return fn(*args, **kwargs)
    -> 1548     return fn(*args, **kwargs)
       1549 finally:
       1550     if callback is not None:


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/llama.py:2542, in PeftModel_fast_forward(self, input_ids, causal_mask, attention_mask, inputs_embeds, labels, output_attentions, output_hidden_states, return_dict, task_ids, num_logits_to_keep, logits_to_keep, **kwargs)
       2531     return self.base_model(
       2532         input_ids = input_ids,
       2533         attention_mask = attention_mask,
       (...)   2539         **kwargs,
       2540     )
       2541 else:
    -> 2542     return self.base_model(
       2543         input_ids = input_ids,
       2544         causal_mask = causal_mask,
       2545         attention_mask = attention_mask,
       2546         inputs_embeds = inputs_embeds,
       2547         labels = labels,
       2548         output_attentions = output_attentions,
       2549         output_hidden_states = output_hidden_states,
       2550         return_dict = return_dict,
       2551         num_logits_to_keep = num_logits_to_keep,
       2552         logits_to_keep = logits_to_keep,
       2553         **kwargs,
       2554     )


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/nn/modules/module.py:1783, in Module._wrapped_call_impl(self, *args, **kwargs)
       1781     return self._compiled_call_impl(*args, **kwargs)  # type: ignore[misc]
       1782 else:
    -> 1783     return self._call_impl(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/nn/modules/module.py:1794, in Module._call_impl(self, *args, **kwargs)
       1789 # If we don't have any hooks, we want to skip the rest of the logic in
       1790 # this function, and just call forward.
       1791 if not (self._backward_hooks or self._backward_pre_hooks or self._forward_hooks or self._forward_pre_hooks
       1792         or _global_backward_pre_hooks or _global_backward_hooks
       1793         or _global_forward_hooks or _global_forward_pre_hooks):
    -> 1794     return forward_call(*args, **kwargs)
       1796 result = None
       1797 called_always_called_hooks = set()


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/peft/tuners/tuners_utils.py:370, in BaseTuner.forward(self, *args, **kwargs)
        369 def forward(self, *args: Any, **kwargs: Any):
    --> 370     return self.model(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/nn/modules/module.py:1783, in Module._wrapped_call_impl(self, *args, **kwargs)
       1781     return self._compiled_call_impl(*args, **kwargs)  # type: ignore[misc]
       1782 else:
    -> 1783     return self._call_impl(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/nn/modules/module.py:1889, in Module._call_impl(self, *args, **kwargs)
       1886     return inner()
       1888 try:
    -> 1889     return inner()
       1890 except Exception:
       1891     # run always called hooks if they have not already been run
       1892     # For now only forward hooks have the always_call option but perhaps
       1893     # this functionality should be added to full backward hooks as well.
       1894     for hook_id, hook in _global_forward_hooks.items():


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/nn/modules/module.py:1837, in Module._call_impl.<locals>.inner()
       1834     bw_hook = BackwardHook(self, full_backward_hooks, backward_pre_hooks)
       1835     args = bw_hook.setup_input_hook(args)
    -> 1837 result = forward_call(*args, **kwargs)
       1838 if _global_forward_hooks or self._forward_hooks:
       1839     for hook_id, hook in (
       1840         *_global_forward_hooks.items(),
       1841         *self._forward_hooks.items(),
       1842     ):
       1843         # mark that always called hook is run


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/trl/trainer/utils.py:1606, in add_fused_lm_head.<locals>._fused_forward(self, fused_lm_head, labels, shift_labels, num_items_in_batch, *args, **kwargs)
       1604     if num_items_in_batch is not None:
       1605         kwargs["num_items_in_batch"] = num_items_in_batch
    -> 1606     return original_forward(*args, **kwargs)
       1608 # The backbone and the LM head are looked up on each call, since FSDP and PEFT replace them after patching
       1609 kwargs["use_cache"] = False


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/llama.py:3757, in _gated_method.<locals>.gated(self, *args, **kwargs)
       3754 @functools.wraps(fast)
       3755 def gated(self, *args, **kwargs):
       3756     if getattr(self, "_unsloth_fast_path", False):
    -> 3757         return fast(self, *args, **kwargs)
       3758     if original is _MISSING:
       3759         return getattr(super(cls, self), name)(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth/models/llama.py:2432, in CausalLM_fast_forward.<locals>._CausalLM_fast_forward(self, input_ids, causal_mask, attention_mask, position_ids, past_key_values, inputs_embeds, labels, use_cache, output_attentions, output_hidden_states, return_dict, num_logits_to_keep, logits_to_keep, *args, **kwargs)
       2420     loss = vocab_parallel_cross_entropy(
       2421         self.lm_head,
       2422         hidden_states,
       (...)   2428         shift = shift_labels is None,
       2429     )
       2430 else:
       2431     # fused_linear_cross_entropy is disabled: T4 raises OutOfResources (needs 98304 shared memory).
    -> 2432     loss = unsloth_fused_ce_loss(
       2433         trainer = None,
       2434         hidden_states = hidden_states,
       2435         lm_head_weight = lm_head,
       2436         lm_head_bias = None,
       2437         labels = labels if shift_labels is None else shift_labels,
       2438         mask = None,
       2439         n_items = n_items,
       2440         scaling = getattr(self, "accelerator_scaler", None),
       2441         target_gb = None,
       2442         torch_compile = True,
       2443         logit_softcapping = logit_softcapping,
       2444         logit_scale_multiply = logit_scale_multiply,
       2445         logit_scale_divide = logit_scale_divide,
       2446         shift_labels = shift_labels is None,
       2447     )
       2448 if not return_dict:
       2449     # Fused CE never materializes logits; use EMPTY_LOGITS like the return_dict branch below (#2068).
       2450     output = (EMPTY_LOGITS,) + outputs[1:]


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/cross_entropy_loss.py:1191, in unsloth_fused_ce_loss(trainer, hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, target_gb, torch_compile, overwrite, shift_labels, lm_head_module, **kwargs)
       1189 # overwrite=True (gradient written into hidden_states) is a memory opt-in the old path implements.
       1190 if not overwrite and _use_chunked_ce(kwargs, target_gb):
    -> 1191     return _chunked_ce(
       1192         hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs,
       1193     )
       1194 if hasattr(scaling, "get_scale"): scaling = scaling.get_scale()
       1196 mapping = dict(
       1197     loss_function = compute_fused_ce_loss,
       1198     hidden_states = hidden_states,
       (...)   1211     compute_gradients = torch.is_grad_enabled(),
       1212 )


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/cross_entropy_loss.py:773, in _chunked_ce(hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs)
        769 if not _chunked_logprob._FUSED_LINEAR:
        770     return _chunked_ce_opaque(
        771         hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs,
        772     )
    --> 773 return _chunked_ce_traced(
        774     hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs,
        775 )


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/cross_entropy_loss.py:780, in _chunked_ce_traced(hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs)
        778 def _chunked_ce_traced(hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels,
        779                        kwargs):
    --> 780     return _chunked_logprob.unsloth_chunked_ce_loss(
        781         hidden_states, lm_head_weight, lm_head_bias, labels, mask = mask, n_items = n_items,
        782         scaling = _scaler_scale(scaling), shift_labels = shift_labels,
        783         ignore_index = int(kwargs.get("ignore_index", -100)),
        784         logit_scale_multiply = kwargs.get("logit_scale_multiply", 0.0),
        785         logit_scale_divide = kwargs.get("logit_scale_divide", 0.0),
        786         logit_softcapping = kwargs.get("logit_softcapping", 0.0),
        787         label_smoothing = float(kwargs.get("label_smoothing", 0.0) or 0.0),
        788         logits_bias = kwargs.get("logits_bias", None),
        789         fp32_head_grad = FP32_HEAD_GRAD,
        790     )


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/chunked_logprob.py:540, in unsloth_chunked_ce_loss(hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, ignore_index, logit_scale_multiply, logit_scale_divide, logit_softcapping, rows_per_chunk, target_gb, label_smoothing, logits_bias, fp32_head_grad)
        537     if rows_per_chunk is None and target_gb is not None:
        538         rows_per_chunk = chunked_logprob_rows(lm_head_weight.shape[0], target_gb = target_gb, device = device)
    --> 540     return fused_linear_cross_entropy(
        541         hidden, lm_head_weight, lm_head_bias, targets, divisor = divisor, scaling = scaling,
        542         ignore_index = ignore_index, logit_scale_multiply = logit_scale_multiply or 0.0,
        543         logit_scale_divide = logit_scale_divide or 0.0, logit_softcapping = logit_softcapping or 0.0,
        544         label_smoothing = label_smoothing or 0.0, logits_bias = logits_bias, fp32_head_grad = fp32_head_grad,
        545         rows_per_chunk = rows_per_chunk,
        546     )
        547 if (label_smoothing or 0.0) != 0.0 or logits_bias is not None or fp32_head_grad:
        548     raise NotImplementedError("Unsloth: label smoothing, logits_bias and fp32 head grads need UNSLOTH_FUSED_LINEAR=1")


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/fused_linear.py:2903, in fused_linear_cross_entropy(hidden, weight, bias, targets, divisor, scaling, ignore_index, logit_scale_multiply, logit_scale_divide, logit_softcapping, label_smoothing, logits_bias, fp32_head_grad, rows_per_chunk)
       2900 if logits_bias is not None:
       2901     # Bart's final_logits_bias is [1, vocab]; a split model may keep it off the head's device.
       2902     logits_bias = logits_bias.reshape(-1).to(device)
    -> 2903 loss = getattr(torch.ops.unsloth_zoo, _CE_OP)(
       2904     hidden2, weight, bias, targets2, divisor, scaling, int(ignore_index),
       2905     float(logit_scale_multiply or 0.0), float(logit_scale_divide or 0.0), float(logit_softcapping or 0.0),
       2906     float(label_smoothing or 0.0), logits_bias, _compute_dtype(hidden, weight),
       2907     need_h, need_w, need_b, bool(fp32_head_grad), int(rows_per_chunk or 0),
       2908 )[0]
       2909 return loss


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_ops.py:1350, in OpOverloadPacket.__call__(self, *args, **kwargs)
       1347 if self._has_torchbind_op_overload and _must_dispatch_in_python(args, kwargs):
       1348     # pyrefly: ignore [bad-argument-type]
       1349     return _call_overload_packet_from_python(self, *args, **kwargs)
    -> 1350 return self._op(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_library/autograd.py:147, in make_autograd_impl.<locals>.autograd_impl(keyset, *args, **keyword_only_args)
        145     result = Generated.apply(*args, Metadata(keyset, keyword_only_args))  # type: ignore[attr-defined]
        146 else:
    --> 147     result = redispatch_no_grad(keyset, args, keyword_only_args)
        148 return result


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_library/autograd.py:43, in make_autograd_impl.<locals>.redispatch_no_grad(keyset, args, kwargs)
         41 def redispatch_no_grad(keyset, args, kwargs):
         42     with _C._AutoDispatchBelowAutograd():
    ---> 43         result = op.redispatch(keyset & _C._after_autograd_keyset, *args, **kwargs)
         44         return result


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_ops.py:925, in OpOverload.redispatch(self, keyset, *args, **kwargs)
        923 pyobj_dispatcher = self._pyobj_dispatcher
        924 if pyobj_dispatcher is not None:
    --> 925     return pyobj_dispatcher.redispatch(keyset, *args, **kwargs)
        926 return self._handle.redispatch_boxed(keyset, *args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_library/custom_ops.py:442, in CustomOpDef.register_kernel.<locals>.inner.<locals>.backend_impl(*args, **kwargs)
        441 def backend_impl(*args, **kwargs):
    --> 442     result = self._backend_fns[device_type](*args, **kwargs)
        444     def get_module():
        445         fn = self._backend_fns[device_type]


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_compile.py:54, in _disable_dynamo.<locals>.inner(*args, **kwargs)
         51     disable_fn = torch._dynamo.disable(fn, recursive, wrapping=False)
         52     fn.__dynamo_disable = disable_fn  # type: ignore[attr-defined]
    ---> 54 return disable_fn(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_dynamo/eval_frame.py:1548, in DisableContext.__call__.<locals>._fn(*args, **kwargs)
       1540             with fx_traceback.annotate(
       1541                 {
       1542                     "_torchdynamo_disable": True,
       (...)   1545                 }
       1546             ):
       1547                 return fn(*args, **kwargs)
    -> 1548     return fn(*args, **kwargs)
       1549 finally:
       1550     if callback is not None:


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/torch/_library/custom_ops.py:503, in CustomOpDef.register_kernel.<locals>.inner.<locals>.wrapped_fn(*args, **kwargs)
        501     return self._init_fn(*args, **kwargs)
        502 else:
    --> 503     return fn(*args, **kwargs)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/fused_linear.py:1939, in _ce_op(hidden, weight, bias, targets, divisor, scaling, ignore_index, mul, div, cap, label_smoothing, logits_bias, compute_dtype, need_h, need_w, need_b, fp32_head_grad, rows)
       1931 @custom_op(f"unsloth_zoo::{_CE_OP}", mutates_args = ())
       1932 def _ce_op(
       1933     hidden: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], targets: torch.Tensor,
       (...)   1936     need_h: bool, need_w: bool, need_b: bool, fp32_head_grad: bool, rows: int,
       1937 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
       1938     CALLS["ce"] += 1
    -> 1939     return _OPS["ce_impl"](hidden, weight, bias, targets, divisor, scaling, ignore_index, mul, div, cap,
       1940                            label_smoothing, logits_bias, compute_dtype, need_h, need_w, need_b, fp32_head_grad,
       1941                            rows)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/fused_linear.py:2116, in _ce_checked(hidden, weight, bias, targets, divisor, scaling, ignore_index, *args)
       2113 elif bool(bad.any()):
       2114     raise IndexError(f"Unsloth: cross entropy target {int(targets[bad][0])} is out of bounds for a vocabulary "
       2115                      f"of {V} (ignore_index = {ignore_index}).")
    -> 2116 return _ce_impl(hidden, weight, bias, targets, divisor, scaling, ignore_index, *args)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/fused_linear.py:1513, in _guarded.<locals>.wrapper(hidden, *args, **kwargs)
       1511 for _ in range(2):
       1512     try:
    -> 1513         return fn(hidden, *args, **kwargs)
       1514     except torch.OutOfMemoryError:
       1515         raise


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/fused_linear.py:1541, in _ce_impl(hidden, weight, bias, targets, divisor, scaling, ignore_index, mul, div, cap, label_smoothing, logits_bias, compute_dtype, need_h, need_w, need_b, fp32_head_grad, rows)
       1539 V = weight.shape[0]
       1540 targets = targets.contiguous()
    -> 1541 idx, n_keep = _keep_index(targets, None, V, ignore_index)
       1542 f32 = dict(device = device, dtype = torch.float32)
       1543 grad_h = torch.zeros((N, H), device = device, dtype = hidden.dtype) if need_h else hidden.new_empty(0)


    File ~/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/unsloth_zoo/fused_losses/fused_linear.py:1486, in _keep_index(targets, mask, vocab_size, ignore_index)
       1484 if mask is not None:
       1485     keep &= mask.to(torch.bool)
    -> 1486 idx = keep.nonzero().squeeze(-1)
       1487 return idx, int(idx.numel())


    KeyboardInterrupt: 



```python
import re
FastLanguageModel.for_inference(model)

val = [json.loads(l) for l in open("data/val.jsonl", encoding="utf-8")]
VAL20 = val[:20]

def generate(messages, max_new_tokens=2048):
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(input_ids=inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)

LINE = re.compile(r"^-\s*([^:\n]+?)\s*:\s*([^|\n]*)", re.M)
def clean(x):
    return x.strip().upper().rstrip(".")

def parse(text):
    roles = {}
    for name, r in LINE.findall(text):
        if name.strip().upper().startswith("NOT FOUND"):
            continue
        roles[clean(name)] = {x.strip().lower() for x in r.split(",") if x.strip()}
    m = re.search(r"Possible irritants:\s*(.*)", text)
    irritants = set()
    if m and not m.group(1).strip().lower().startswith("none"):
        irritants = {clean(x) for x in m.group(1).split(",") if x.strip()}
    v = re.search(r"Verdict:\s*(\w+)", text)
    return roles, irritants, (v.group(1).lower() if v else None)

def score(outputs, examples):
    tp = fp = fn = itp = ifp = ifn = verdict_ok = fmt_ok = covered = total_ing = 0
    for out, e in zip(outputs, examples):
        g_roles, g_irr, g_v = parse(e["completion"][0]["content"])
        p_roles, p_irr, p_v = parse(out)
        gold = {(n, r) for n, rs in g_roles.items() for r in rs}
        pred = {(n, r) for n, rs in p_roles.items() if n in g_roles for r in rs}
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
        itp += len(g_irr & p_irr); ifp += len(p_irr - g_irr); ifn += len(g_irr - p_irr)
        verdict_ok += (p_v == g_v)
        fmt_ok += bool(p_roles) and p_v is not None and "Possible irritants:" in out
        covered += len(set(p_roles) & set(g_roles)); total_ing += len(g_roles)
    n = len(examples)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    ip = itp / max(itp + ifp, 1); ir = itp / max(itp + ifn, 1)
    return {"role_F1": round(2 * p * r / max(p + r, 1e-9), 3),
            "irritant_precision": round(ip, 3), "irritant_recall": round(ir, 3),
            "verdict_accuracy": round(verdict_ok / n, 3), "format_ok": round(fmt_ok / n, 3),
            "ingredients_covered": round(covered / max(total_ing, 1), 3)}

outputs = []
start = time.time()
for i, e in enumerate(VAL20):
    outputs.append(generate(e["prompt"]))
    print(f"{i + 1}/20 done ({int(time.time() - start)} s)")

with open("results/val20_qlora_run1.jsonl", "w", encoding="utf-8") as f:
    for out, e in zip(outputs, VAL20):
        f.write(json.dumps({"code": e["code"], "output": out}, ensure_ascii=False) + "\n")

print("\nBASELINE ZERO-SHOT: role_F1 0.479 | verdict 0.0")
print("FINE-TUNED:        ", score(outputs, VAL20))
print("\n--- Example fine-tuned answer ---\n", outputs[0][:1500])
```


```python
import os, shutil
os.environ["CC"] = shutil.which("gcc")

from unsloth import FastLanguageModel
import torch, json

model, tokenizer = FastLanguageModel.from_pretrained(
    "outputs/lora_run1", max_seq_length=4096, load_in_4bit=True)
FastLanguageModel.for_inference(model)

val = [json.loads(l) for l in open("data/val.jsonl", encoding="utf-8")]
e = val[0]

inputs = tokenizer.apply_chat_template(e["prompt"], add_generation_prompt=True, return_tensors="pt").to("cuda")
print("--- End of the prompt the model sees ---")
print(tokenizer.decode(inputs[0][-15:]))

with torch.no_grad():
    out = model.generate(input_ids=inputs, max_new_tokens=600, do_sample=False)
print("\n--- Model answer ---")
print(tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=False)[:1500])
```

    🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.


    /home/meta8/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm
    W1221 14:59:00.547000 1169 site-packages/torch/utils/_pytree.py:630] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.
    W1221 14:59:00.571000 1169 site-packages/torch/utils/_pytree.py:630] <enum 'ScaleCalculationMode'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.


    Unsloth: xformers does not load with torch 2.14.1+cu130, using PyTorch attention (UNSLOTH_ENABLE_LOGGING=1 for the fix).
    🦥 Unsloth Zoo will now patch everything to make training faster!
    ==((====))==  Unsloth 2026.11.13: Fast Qwen3 patching. Transformers: 5.17.0.
       \\   /|    NVIDIA GeForce RTX 3060. Num GPUs = 1. Max memory: 12.0 GB. Platform: Linux.
    O^O/ \_/ \    Torch: 2.14.1+cu130. CUDA: 8.6. CUDA Toolkit: 13.0. Triton: 3.8.0
    \        /    Bfloat16 = TRUE. FA [Xformers = None. FA2 = False]
     "-____-"     Free license: http://github.com/unslothai/unsloth
    Unsloth: Fast downloading is enabled - ignore downloading bars which are red colored!


    Loading weights: 100%|██████████████████████████████████████████████████████████████| 398/398 [00:02<00:00, 163.24it/s]
    Unsloth 2026.11.13 patched 36 layers with 36 QKV layers, 36 O layers and 36 MLP layers.
    Both `max_new_tokens` (=600) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    Unsloth: compiling each transformer block as one region (Qwen3DecoderLayer).
    --- End of the prompt the model sees ---
     Citral, Geraniol, Coumarin<|im_end|>
    <|im_start|>assistant
    
    
    --- Model answer ---
    </tool_call>
    
    </tool_call>
    
    </tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <tool_call>
    
    <t



```python
import time

data["val"] = data["val"].filter(lambda ex: len(tokenizer(ex["text"])["input_ids"]) <= 2048)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=data["train"],
    eval_dataset=data["val"],
    args=SFTConfig(
        dataset_text_field="text",
        packing=False,
        padding_free=False,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        per_device_eval_batch_size=2,
        num_train_epochs=2,
        learning_rate=2e-4,
        warmup_steps=5,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        weight_decay=0.01,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=20,
        save_strategy="no",
        seed=42,
        output_dir="outputs/run2",
        report_to="none",
    ),
)

trainer = train_on_responses_only(trainer,
    instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

ex = trainer.train_dataset[0]
kept = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
print("--- What the model will learn to write (should be ONLY the answer) ---")
print(tokenizer.decode(kept)[:700])
print("\nTokens trained on:", len(kept), "of", len(ex["input_ids"]))
```

    Filter: 100%|███████████████████████████████████████████████████████████████| 104/104 [00:00<00:00, 1233.64 examples/s]
    Unsloth: Tokenizing ["text"] (num_proc=6): 100%|█████████████████████████████| 672/672 [00:05<00:00, 121.32 examples/s]
    Unsloth: Tokenizing ["text"] (num_proc=6): 100%|██████████████████████████████| 104/104 [00:05<00:00, 19.84 examples/s]
    Map: 100%|██████████████████████████████████████████████████████████████████| 672/672 [00:00<00:00, 6144.16 examples/s]
    Map: 100%|██████████████████████████████████████████████████████████████████| 104/104 [00:00<00:00, 5357.43 examples/s]

    --- What the model will learn to write (should be ONLY the answer) ---
    - AQUA: other | H2O (oxidane)
    - GLYCERIN: humectant, skin conditioning, skin protecting, fragrance | C3H8O3 (propane-1,2,3-triol)
    - DIETHYLHEXYL CARBONATE: emollient, skin conditioning | C17H34O3 (bis(2-ethylhexyl) carbonate)
    - STEARIC ACID: other | C18H36O2 (octadecanoic acid)
    - PARAFFINUM LIQUIDUM: emollient, skin protecting
    - SODIUM HYDROXYPROPYL STARCH PHOSPHATE: other
    - GLYCERYL STEARATE SE: other
    - DIMETHICONE: emollient, skin conditioning, skin protecting
    - GLYCINE SOJA OIL: emollient, skin conditioning, fragrance
    - HELIANTHUS ANNUUS SEED OIL: emollient
    - POTASSIUM LACTATE: humectant, skin conditioning
    - GLYCERYL STEARATE: emollient | C21H42O4 (2,3-dihydroxypropyl octadecanoate)
    - CET
    
    Tokens trained on: 712 of 1131


    



```python
data = data.map(lambda ex: {"text": ex["text"].replace("<think>\n\n</think>\n\n", "")})
print(data["train"][0]["text"][-300:])
```

    Map: 100%|█████████████████████████████████████████████████████████████████| 672/672 [00:00<00:00, 19583.35 examples/s]
    Map: 100%|█████████████████████████████████████████████████████████████████| 104/104 [00:00<00:00, 12766.55 examples/s]

    ETINYL PALMITATE: skin conditioning | C36H60O2
    - DIAZOLIDINYL UREA: other | C8H14N4O7
    - PARFUM: fragrance
    - Not found in CosIng: SOY LECITHIN
    Possible irritants: PARFUM
    Verdict: Can help dry skin (has humectants and emollients), but contains possible irritants for itchy or sensitive skin.<|im_end|>
    


    



```python
start = time.time()
trainer.train()
minutes = round((time.time() - start) / 60, 1)

model.save_pretrained("outputs/lora_run2")
tokenizer.save_pretrained("outputs/lora_run2")
json.dump(trainer.state.log_history, open("results/train_log_run2.json", "w"))
print("Training time:", minutes, "minutes")
print("Peak GPU memory:", round(torch.cuda.max_memory_reserved() / 1e9, 1), "GB")
```

    The tokenizer has new PAD/BOS/EOS tokens that differ from the model config and generation config. The model config and generation config were aligned accordingly, being updated with the tokenizer's values. Updated tokens: {'bos_token_id': None}.
    ==((====))==  Unsloth - 2x faster free finetuning | Num GPUs used = 1
       \\   /|    Num examples = 672 | Num Epochs = 2 | Total steps = 168
    O^O/ \_/ \    Batch size per device = 2 | Gradient accumulation steps = 4
    \        /    Data Parallel GPUs = 1 | Total batch size (2 x 4 x 1) = 8
     "-____-"     Trainable parameters = 33,030,144 of 4,055,498,240 (0.81% trained)


    Unsloth: Will smartly offload gradients to save VRAM!
    Unsloth: gradient checkpointing skips the recompute of decoder layers whose activations fit in free VRAM (UNSLOTH_GC_KEEP_LAYERS = 0 turns this off).




    <div>

      <progress value='168' max='168' style='width:300px; height:20px; vertical-align: middle;'></progress>
      [168/168 53:22, Epoch 2/2]
    </div>
    <table border="1" class="dataframe">
  <thead>
 <tr style="text-align: left;">
      <th>Step</th>
      <th>Training Loss</th>
      <th>Validation Loss</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>20</td>
      <td>0.228733</td>
      <td>0.187881</td>
    </tr>
    <tr>
      <td>40</td>
      <td>0.111091</td>
      <td>0.108658</td>
    </tr>
    <tr>
      <td>60</td>
      <td>0.081802</td>
      <td>0.077167</td>
    </tr>
    <tr>
      <td>80</td>
      <td>0.059542</td>
      <td>0.059992</td>
    </tr>
    <tr>
      <td>100</td>
      <td>0.036501</td>
      <td>0.053382</td>
    </tr>
    <tr>
      <td>120</td>
      <td>0.033313</td>
      <td>0.048196</td>
    </tr>
    <tr>
      <td>140</td>
      <td>0.032273</td>
      <td>0.044147</td>
    </tr>
    <tr>
      <td>160</td>
      <td>0.030824</td>
      <td>0.041877</td>
    </tr>
    <tr>
      <td>168</td>
      <td>0.028079</td>
      <td>0.041460</td>
    </tr>
  </tbody>
</table><p>


    Unsloth: Double buffering enabled (parallel H2D + compute) for backward pass.


    Filter: 100%|███████████████████████████████████████████████████████████████| 104/104 [00:00<00:00, 4496.11 examples/s]
    Unsloth: Restored added_tokens_decoder metadata in outputs/lora_run2/tokenizer_config.json.


    Training time: 54.3 minutes
    Peak GPU memory: 13.4 GB



```python
import os, shutil
os.environ["CC"] = shutil.which("gcc")

from unsloth import FastLanguageModel
import torch, json

model, tokenizer = FastLanguageModel.from_pretrained(
    "outputs/lora_run2", max_seq_length=4096, load_in_4bit=True)
FastLanguageModel.for_inference(model)

val = [json.loads(l) for l in open("data/val.jsonl", encoding="utf-8")]
e = val[0]
inputs = tokenizer.apply_chat_template(e["prompt"], add_generation_prompt=True, return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(input_ids=inputs, max_new_tokens=1500, do_sample=False)

print("--- FINE-TUNED ANSWER ---")
print(tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)[:1500])
print("\n--- CORRECT ANSWER ---")
print(e["completion"][0]["content"][:1500])
```

    🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.


    /home/meta8/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm
    W1221 16:30:09.151000 2139 site-packages/torch/utils/_pytree.py:630] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.
    W1221 16:30:09.178000 2139 site-packages/torch/utils/_pytree.py:630] <enum 'ScaleCalculationMode'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.


    Unsloth: xformers does not load with torch 2.14.1+cu130, using PyTorch attention (UNSLOTH_ENABLE_LOGGING=1 for the fix).
    🦥 Unsloth Zoo will now patch everything to make training faster!
    ==((====))==  Unsloth 2026.11.13: Fast Qwen3 patching. Transformers: 5.17.0.
       \\   /|    NVIDIA GeForce RTX 3060. Num GPUs = 1. Max memory: 12.0 GB. Platform: Linux.
    O^O/ \_/ \    Torch: 2.14.1+cu130. CUDA: 8.6. CUDA Toolkit: 13.0. Triton: 3.8.0
    \        /    Bfloat16 = TRUE. FA [Xformers = None. FA2 = False]
     "-____-"     Free license: http://github.com/unslothai/unsloth
    Unsloth: Fast downloading is enabled - ignore downloading bars which are red colored!


    Loading weights: 100%|███████████████████████████████████████████████████████████████| 398/398 [00:08<00:00, 44.32it/s]
    Unsloth 2026.11.13 patched 36 layers with 36 QKV layers, 36 O layers and 36 MLP layers.
    Both `max_new_tokens` (=1500) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    Unsloth: compiling each transformer block as one region (Qwen3DecoderLayer).
    --- FINE-TUNED ANSWER ---
    - AQUA: other | H2O (oxidane)
    - COCOS NUCIFERA OIL: skin conditioning, fragrance
    - SIMMONDSIA CHINENSIS SEED OIL: emollient, skin conditioning
    - ALCOHOL: other | C2H6O (ethanol)
    - PERSEA GRATISSIMA OIL: skin conditioning
    - CANNABIS SATIVA SEED OIL: skin conditioning
    - POGOSTEMON CABLIN LEAF OIL: fragrance
    - CITRUS AURANTIFOLIA OIL: fragrance
    - QUILLAJA SAPONARIA WOOD EXTRACT: other
    - XANTHAN GUM: skin conditioning
    - TOCOPHEROL: other
    - LIMONENE: fragrance | C10H16 (1-methyl-4-prop-1-en-2-ylcyclohexene)
    - LINALOOL: fragrance | C10H18O (3,7-dimethylocta-1,6-dien-3-ol)
    - CITRAL: fragrance | C10H16O ((2E)-3,7-dimethylocta-2,6-dienal)
    - GERANIOL: fragrance | C10H18O ((2E)-3,7-dimethylocta-2,6-dien-1-ol)
    - COUMARIN: fragrance | C9H6O2 (chromen-2-one)
    Possible irritants: LIMONENE, LINALOOL, CITRAL, GERANIOL, COUMARIN
    Verdict: Less suited for dry skin (no humectants).
    
    --- CORRECT ANSWER ---
    - AQUA: other | H2O (oxidane)
    - COCOS NUCIFERA OIL: skin conditioning, fragrance
    - SIMMONDSIA CHINENSIS SEED OIL: emollient, skin conditioning
    - ALCOHOL: other | C2H6O (ethanol)
    - PERSEA GRATISSIMA OIL: skin conditioning
    - CANNABIS SATIVA SEED OIL: emollient, skin conditioning
    - POGOSTEMON CABLIN LEAF OIL: other
    - CITRUS AURANTIFOLIA OIL: skin conditioning, fragrance
    - QUILLAJA SAPONARIA WOOD EXTRACT: skin conditioning
    - XANTHAN GUM: skin conditioning
    - TOCOPHEROL: other
    - LIMONENE: fragrance | C10H16 (1-methyl-4-prop-1-en-2-ylcyclohexene)
    - LINALOOL: fragrance | C10H18O (3,7-dimethylocta-1,6-dien-3-ol)
    - CITRAL: fragrance | C10H16O ((2E)-3,7-dimethylocta-2,6-dienal)
    - GERANIOL: fragrance | C10H18O ((2E)-3,7-dimethylocta-2,6-dien-1-ol)
    - COUMARIN: fragrance | C9H6O2 (chromen-2-one)
    Possible irritants: LIMONENE, LINALOOL, CITRAL, GERANIOL, COUMARIN
    Verdict: Less suited for dry skin (no humectants).



```python
import re, time

def generate(messages, max_new_tokens=2048):
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(input_ids=inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)

LINE = re.compile(r"^-\s*([^:\n]+?)\s*:\s*([^|\n]*)", re.M)
def clean(x):
    return x.strip().upper().rstrip(".")

def parse(text):
    roles = {}
    for name, r in LINE.findall(text):
        if name.strip().upper().startswith("NOT FOUND"):
            continue
        roles[clean(name)] = {x.strip().lower() for x in r.split(",") if x.strip()}
    m = re.search(r"Possible irritants:\s*(.*)", text)
    irritants = set()
    if m and not m.group(1).strip().lower().startswith("none"):
        irritants = {clean(x) for x in m.group(1).split(",") if x.strip()}
    v = re.search(r"Verdict:\s*(\w+)", text)
    return roles, irritants, (v.group(1).lower() if v else None)

def score(outputs, examples):
    tp = fp = fn = itp = ifp = ifn = verdict_ok = fmt_ok = covered = total_ing = 0
    for out, e in zip(outputs, examples):
        g_roles, g_irr, g_v = parse(e["completion"][0]["content"])
        p_roles, p_irr, p_v = parse(out)
        gold = {(n, r) for n, rs in g_roles.items() for r in rs}
        pred = {(n, r) for n, rs in p_roles.items() if n in g_roles for r in rs}
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
        itp += len(g_irr & p_irr); ifp += len(p_irr - g_irr); ifn += len(g_irr - p_irr)
        verdict_ok += (p_v == g_v)
        fmt_ok += bool(p_roles) and p_v is not None and "Possible irritants:" in out
        covered += len(set(p_roles) & set(g_roles)); total_ing += len(g_roles)
    n = len(examples)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    ip = itp / max(itp + ifp, 1); ir = itp / max(itp + ifn, 1)
    return {"role_F1": round(2 * p * r / max(p + r, 1e-9), 3),
            "irritant_precision": round(ip, 3), "irritant_recall": round(ir, 3),
            "verdict_accuracy": round(verdict_ok / n, 3), "format_ok": round(fmt_ok / n, 3),
            "ingredients_covered": round(covered / max(total_ing, 1), 3)}

VAL20 = val[:20]
outputs = []
start = time.time()
for i, e in enumerate(VAL20):
    outputs.append(generate(e["prompt"]))
    print(f"{i + 1}/20 done ({int(time.time() - start)} s)")

with open("results/val20_qlora_run2.jsonl", "w", encoding="utf-8") as f:
    for out, e in zip(outputs, VAL20):
        f.write(json.dumps({"code": e["code"], "output": out}, ensure_ascii=False) + "\n")

print("\nBASELINE ZERO-SHOT: role_F1 0.479 | irritant P 0.619 R 0.672 | verdict 0.0 | format 1.0")
print("BASELINE FEW-SHOT:  role_F1 0.461 | irritant P 0.71 R 0.845 | verdict 0.0 | format 0.95")
print("FINE-TUNED (run 2):", score(outputs, VAL20))
```

    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    1/20 done (8 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    2/20 done (24 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    3/20 done (36 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    4/20 done (49 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    5/20 done (64 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    6/20 done (71 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    7/20 done (80 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    8/20 done (90 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    9/20 done (114 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    10/20 done (124 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    11/20 done (148 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    12/20 done (161 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    13/20 done (183 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    14/20 done (196 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    15/20 done (210 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    16/20 done (222 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    17/20 done (233 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    18/20 done (248 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    19/20 done (263 s)
    20/20 done (273 s)
    
    BASELINE ZERO-SHOT: role_F1 0.479 | irritant P 0.619 R 0.672 | verdict 0.0 | format 1.0
    BASELINE FEW-SHOT:  role_F1 0.461 | irritant P 0.71 R 0.845 | verdict 0.0 | format 0.95
    FINE-TUNED (run 2): {'role_F1': 0.962, 'irritant_precision': 1.0, 'irritant_recall': 0.983, 'verdict_accuracy': 0.95, 'format_ok': 1.0, 'ingredients_covered': 0.996}



```python

```
