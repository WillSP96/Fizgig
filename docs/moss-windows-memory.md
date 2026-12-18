# MOSS text encoder memory on Windows

The text cache uses the encoder file chosen in Preferences. Changing transformer precision does not select another encoder file. Automatic loading estimates the RAM needed for the encoder and checks available RAM and VRAM. It can stream layers from disk even on a computer with 32 GB or more installed.

A large BF16 encoder can temporarily use about twice its file size in Windows committed memory during mapping. Check Task Manager → Performance → Memory → Committed. Error 1455 indicates that Windows could not provide enough commit. A native access violation during this step can have other causes.

Close other applications or increase the Windows paging file. To try disk streaming, close Fizgig, open PowerShell in the installation folder and run the following. The variable applies to launches from that shell.

```powershell
$env:FIZGIG_TE_FROM_FILE = "1"
& ".\Launch Fizgig.bat"
```

Remove the variable from the shell to restore Auto. Setting it to 0 explicitly bypasses the disk streaming safeguard.

## Diagnostics

Set FIZGIG_MOSS_TEXT_TRACE to 1 in the launching shell to record memory, reader, tensor and layer details in the cache subprocess log. The following optional probes use the configured single BF16 encoder and existing Python installation. Close Fizgig first. Each stage runs separately because a native fault can end the process. The probes can temporarily consume substantial commit. They do not train or modify model weights.

```powershell
& ".\venv\Scripts\python.exe" -u .\moss_reader_probe.py
& ".\venv\Scripts\python.exe" -u .\moss_context_probe.py --inspect
& ".\venv\Scripts\python.exe" -u .\moss_commit_probe.py
```

Compare full embedding hashes, stage exit codes and the free commit immediately before each mapping. Record Python, Torch and safetensors versions. A successful run with more free commit does not exclude pressure in another run.
