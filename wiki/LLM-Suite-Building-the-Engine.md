# Building the Engine

RulZ runs models with `llama-server.exe` from [llama.cpp](https://github.com/ggml-org/llama.cpp). It starts **one `llama-server` process per loaded model**, each on its own port bound to `127.0.0.1`, and talks to it over HTTP. This keeps every model's settings, log and crashes separate.

You can use a prebuilt Windows release from the llama.cpp releases page, or build your own for the best match to your GPU.

## Building with CUDA

You need **Visual Studio 2022** (with the C++ workload), **CMake** and the **NVIDIA CUDA Toolkit**.

The paths below use a clone of llama.cpp at `C:\coding\llama.cpp`, the checkout the app searches by default. If yours is elsewhere, use your own folder and set it under **Settings → Engine**.

```
cmake -S C:\coding\llama.cpp -B C:\coding\llama.cpp\build-cuda -G "Visual Studio 17 2022" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89;120" -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build C:\coding\llama.cpp\build-cuda --config Release --target llama-server -j
```

The CUDA build takes a while; 20 to 40 minutes is normal.

`CMAKE_CUDA_ARCHITECTURES` should list the GPUs you own:

| GPU generation | Value |
| --- | --- |
| RTX 20 series | `75` |
| RTX 30 series | `86` |
| RTX 40 series | `89` |
| RTX 50 series | `120` |

Separate multiple values with a semicolon, as in the example above for a machine with a 40- and a 50-series card. Use a **separate build folder** (such as `build-cuda`) so an existing CPU build stays untouched.

Check the result:

```
C:\coding\llama.cpp\build-cuda\bin\Release\llama-server.exe --list-devices
```

It should list every GPU you expect.

## Telling RulZ where it is

RulZ looks, in order, in:

1. the folder set in **Settings → Engine** (a folder containing `llama-server.exe`, or the file itself);
2. the app's default search places, which assume a llama.cpp checkout at `C:\coding\llama.cpp`: `build-cuda\bin\Release` and `build-cuda\bin` in it;
3. `build\bin\Release` and `build\bin` in the same checkout.

Use **Settings → Engine → Browse** or type the folder, then press **Test**. The card shows the engine version and the GPUs it found, or the exact error if it could not start.

## DLLs and the PATH

A program started from Explorer gets a smaller `PATH` than one started from a terminal, so DLLs that happen to be found in your terminal may be missing for the app. RulZ helps by adding these folders, when they exist, to the PATH of every `llama-server` it starts:

- the CUDA runtime: `%CUDA_PATH%\bin\x64` and `%CUDA_PATH%\bin`;
- OpenSSL: `C:\OpenSSL-Win64\bin`, `C:\Program Files\OpenSSL-Win64\bin` and `C:\Program Files\OpenSSL\bin`.

If your DLLs live somewhere else, the simplest fix is to copy them next to `llama-server.exe` (for OpenSSL, `libcrypto-3-x64.dll` and `libssl-3-x64.dll`). If `llama-server` still fails to start with Windows error `0xC0000135`, see [Troubleshooting](LLM-Suite-Troubleshooting#llama-server-failed-to-start).

## GPU numbering

Since 0.84.1 the app remembers your cards: "GPU0" and "GPU1" in RulZ stay the same cards even when Windows lists them in another order after a restart. Your saved GPU choices and custom splits keep pointing at the right card.

The numbers in RulZ can then differ from the ones in `nvidia-smi` or Task Manager. **Go by the card's name.**

<details>
<summary>How the order is chosen, and how to reset it</summary>

- Child processes get `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so CUDA lists the cards in the same order as `nvidia-smi`. Without this, CUDA numbers faster cards first, which can differ on machines with two different GPUs.
- llama.cpp gets the cards in RulZ's order through `CUDA_VISIBLE_DEVICES`, when there are two or more.
- The first time, the order comes from your newest [benchmark](LLM-Suite-Model-Library#benchmarking-load-settings) that names the same cards, else from `nvidia-smi`.
- A new card gets the next number. A card you take out gets its old place back when it returns.
- The order is kept in `gpu-order.json` in the app's data folder. To start over, close the app and delete that file.
- If the cards cannot be read when the app starts, it keeps the order from `nvidia-smi` until you restart the app.
- If you set `CUDA_VISIBLE_DEVICES` yourself in Windows, the app leaves it alone and numbers the cards as before.

</details>

## Options of the fork

Some load settings need a build of the llama.cpp fork rather than an official release:

- the automatic GPU cache and faster repeated text (0.69.0);
- [Decensor](LLM-Suite-Loading-Models#decensor-0940) (0.94.0, the fork's `--decensor`).

The app asks each build once which options it has (`llama-server --help`). A setting the build does not have is shown as unavailable. A load that wants it goes on without it and says so in the load log.

## Keeping the engine up to date

New llama.cpp versions add model architectures and speed-ups, and RulZ passes recent flags such as `--spec-type` for [speculative decoding](LLM-Suite-Loading-Models#speculative-decoding). If a new model fails to load with an "unknown architecture" error, update llama.cpp, rebuild, and press **Test** in **Settings → Engine**.

### Update from the app (0.66.0)

**Settings → Engine** can do the update and rebuild for you, if your engine was built from a llama.cpp git checkout. In short: **Check**, **Update**, then **Switch now** once the new build is ready. **Switch back** returns to the old build.

- **You need** Visual Studio Build Tools and the CUDA toolkit.
- **It takes** about 10 to 30 minutes, and uses the CPU and the CUDA compiler (no GPU work).
- **Your llama.cpp checkout moves forward** to the new release. If it has uncommitted changes or commits of its own, the update stops without changing them.
- **Your engine is not touched** until you press **Switch now**. Loaded models must be unloaded first; the dialog offers to do that.

<details>
<summary>What each step does</summary>

**1. Check** shows the build you run, the build your checkout is at, and the newest llama.cpp build release (`b<N>`).

**2. Update** moves your checkout forward to that release.

- It asks once to add the official repository as a remote named `upstream`.
- It only ever fast-forwards: it never merges, rebases, resets or pushes.
- It stops without changing anything if your checkout has uncommitted changes or commits of its own.
- Untracked files are listed as a warning.
- If your checkout is already past that release, it is built as it is, with a warning. Rentals then ask for a release with that build number, which may not exist; if one fails, set the rental build on the [vast.ai](LLM-Suite-vast-ai) page.

**3. The build** goes into a new folder next to the build folder in use, `build-cuda-b<N>`.

- It uses the same CMake options as the build you run. The confirm dialog shows them.
- A live log shows progress. **Cancel** works while CMake runs, and the half-built folder goes to the Recycle Bin.
- After `llama-server` it builds `llama-quantize`, `llama-imatrix` and `llama-perplexity`, each only when it is next to the `llama-server` in use (0.115.0). If one of them fails, you get a warning and can still switch to the new build.

**4. The test** runs the new `llama-server.exe` with `--version` and `--list-devices`.

**5. Switch now** moves the app to the new build. If the new build doesn't start, the app stays on the old one.

**6. Switch back** returns to the previous build in one click. It does not move the checkout back, so the [PEFT adapter converter](LLM-Suite-Model-Library#converting-a-peft-adapter) keeps the newer conversion script.

**7. Clean up old builds** lists older updater builds with their sizes and sends the ones you tick to the Recycle Bin. It never offers the build in use, the previous one, your original build or a build that a model's load settings are pinned to.

</details>

<details>
<summary>Builds made with Ninja or NMake (0.66.1)</summary>

- These also work, including ones in a folder outside the checkout: the checkout is found from the build's `CMakeCache.txt`.
- The build uses the same compiler version as the build in use. If that compiler has since been updated or removed, the updater stops and asks you to reconfigure the build once by hand.
- First real update (2026-12-14, 0.66.1): a Ninja + ccache build moved from build 12990 to 13264 in about 25 minutes, the switch worked, and a model loaded and answered on the new build.

</details>

Rentals on [vast.ai](LLM-Suite-vast-ai) install the official release with the same build number as this PC's engine, so after a switch the next rental installs the new build too.
