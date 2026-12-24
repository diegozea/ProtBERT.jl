# API reference

Use the `ProtBERT.` prefix to distinguish these calls from functions with
similar names in other packages.

```@docs
ProtBERT
```

## Load and identify a checkpoint

```@docs
ProtBERT.load_pretrained
ProtBERT.checkpoint_identity
ProtBERT.checkpoint_files
ProtBERT.load_parameters
ProtBERT.save_parameters
```

## Prepare inputs and run inference

```@docs
ProtBERT.tokenize
ProtBERT.TokenBatch
ProtBERT.encode
ProtBERT.embeddings
ProtBERT.attentions
ProtBERT.masked_logits
ProtBERT.predict_masked
ProtBERT.OutputCache
```

## Lux layer and training

```@docs
ProtBERT.BertEncoder
ProtBERT.inference_input
ProtBERT.training_batch
ProtBERT.MLMBatch
ProtBERT.training_loss
ProtBERT.training_objective
ProtBERT.loss_and_gradient
ProtBERT.GradientWorkspace
ProtBERT.loss_and_gradient!
ProtBERT.with_parameters
ProtBERT.parameter_snapshot
```

## Devices and numerical settings

```@docs
ProtBERT.numerical_profile
ProtBERT.cpu_math
ProtBERT.resolve_device
ProtBERT.device_transfer
ProtBERT.on_device
ProtBERT.cuda_channel_sum
```
