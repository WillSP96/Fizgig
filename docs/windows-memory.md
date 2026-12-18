# Loading large checkpoints on Windows

If Windows reports error 1455 or the paging file is too small while loading a model, try direct reads. Close Fizgig and run these commands in PowerShell from the installation folder.

```powershell
$env:FIZGIG_WINDOWS_MEMORY_GUARD = "1"
& ".\Launch Fizgig.bat"
```

Close that shell and launch normally to restore the defaults. The option is off by default and has no effect outside Windows.

## What changes

A mapped checkpoint can use Windows commit capacity at the same time as copies of its weights. The peak depends on the loader, device and conversions. The guard reads each tensor into its own CPU buffer and moves it to the requested device without mapping the whole file. It also disables NumPy memory maps in Fizgig’s shared tensor readers.

This applies to Fizgig’s own safetensors model readers, including Flux 3, Qwen Image 2.1, MOSS Image, ViMoo and Klein. It leaves precision and training settings unchanged. Direct reads may be slower and may use more resident RAM than file-backed inference. A loader that keeps the full model in memory still needs room for the weights and any conversions. Loading handled inside external libraries, such as Diffusers or Transformers, and other file formats is outside this option.

## MOSS Image text encoder

The guard also checks available RAM and checkpoint size before loading the MOSS encoder. If memory is tight, MOSS can read layers from disk as needed while keeping BF16 precision. With the guard enabled, `FIZGIG_TE_FROM_FILE=1` forces that layer streaming and `FIZGIG_TE_FROM_FILE=0` disables it. Neither setting changes the shared reader switch.

For MOSS text cache diagnostics, set `$env:FIZGIG_MOSS_TEXT_TRACE = "1"` before launch. This separately enables memory, tensor and layer logging. An access violation alone does not identify the cause.
