# MOSS text encoder memory on Windows

By default, MOSS loads the text encoder on the GPU when at least 18 GiB of VRAM is free. With less VRAM it streams layers from RAM, or from disk on machines with less than 30 GiB of installed RAM. The transformer precision setting leaves the encoder file unchanged.

## Optional memory guard

If Windows reports error 1455 while loading the encoder, close other applications or check the committed memory limit in Task Manager under Performance → Memory. A native access violation alone does not identify the cause.

To let MOSS consider available RAM and checkpoint size even when the GPU can hold the encoder, close Fizgig and launch it from PowerShell in the installation folder.

```powershell
$env:FIZGIG_MOSS_MEMORY_GUARD = "1"
& ".\Launch Fizgig.bat"
```

The guard estimates how much RAM loading and decoding the encoder may take. If memory is tight it reads one layer at a time from disk. This keeps BF16 precision and can slow caption processing. With the guard enabled, `FIZGIG_TE_FROM_FILE=1` forces disk streaming and `FIZGIG_TE_FROM_FILE=0` disables it.

For detailed diagnostics, set `$env:FIZGIG_MOSS_TEXT_TRACE = "1"` before launch. This independently enables memory, tensor and layer logging in the existing text cache process. Either option enables Windows mapping diagnostics.

Close the shell and relaunch normally to restore the defaults.
