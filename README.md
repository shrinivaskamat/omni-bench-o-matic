# VLLM Bench-o-matic

When you want to optimize VLLM configuration for performance, there are a lot of parameters to tweak. This tool, a purpose built solution spinelessly inspired by [Ramble](https://github.com/GoogleCloudPlatform/ramble) developed by our dear HPC team, allows you to:

* Define a set of parameters and a list of values for each of them  
* Run all the combinations of `vllm serve` and vllm’s `benchmark_serving.py` parameters
* Get the best configuration according to a metric (lowest / highest value) per model  
* Order all configurations results accordingly in a CSV file

## Usage - Bencher.py

### Prerequisites

- A HuggingFace token, to get models.  
- A bucket, backend for GCSFuse, to cache models and speedup each `vllm serve` startup time.  
- VM (TPU / GPU) Service Account as Object-user role on this bucket
- `vllm-bench` Rust client from [vLLM](https://github.com/vllm-project/vllm/blob/main/rust/src/bench/README.md)

Assuming you are running from dockerhub `vllm/vllm-tpu` image (I haven’t tested yet on GPU image, but should be similar), set TOKEN and BUCKET variables in `prereqs.sh` and run it to install GCSFuse, …

### Configure

All is defined in bencher.json. It is a list of dictionaries, each one is an experiment configuration. An experiment is made of 4 top level keys:

- "accel_count": number of TPU / GPU chips  
- "models": List of models  
- "server" (vllm serve parameters):   
  - "env": a dictionary of environment variables you want to set for `vllm serve`  
  - "fixed_arguments": a string of arguments that will be used for all runs  
- "request" (benchmark_serving.py parameters):  
  - "fixed_arguments": a string of arguments that will be used for all runs

You can then add any argument to both `server` and `request` dictionaries as keys this way:

- if you want to test `--foo` with values `42` and `64` to `vllm serve`, add the following key / values to `server` dictionary:  
- `"foo": [42, 64]`  
- Please note than key's value **MUST** be a list

**Please note that it will run ALL combination, and `vllm serve` can take minutes to start for each experiment, so it could be loooong!**

### Run

Typical command line is `./bencher.py -c bencher.json -i -d -l median_e2el_ms`:

- `-i` ignore errors: some configurations can’t work, so `vllm serve` will fail to start. This way, it will continue to the next configuration instead of exiting.  
- `-d` will display results ongoingly  
- `-l median_e2el_ms` will for each model:  
  - return the best run with lowest `median_e2el_ms` value  
  - sort results in the final CSV from the lowest to highest `median_e2el_ms` run

By default, a CSV file per experiment and per model will be generated, named `<MODEL>_<Expermiment_ID>_synthesis_YYMMDDHHMMSS.csv`

### Known issues
* Always use full path in JSON configuration file and in code. Don't `--download_dir ~/models` but do `--download_dir /models` for example. It won't work and have strange behaviours.
* When running in a container, because of the way layers are managed and because of GCSFuse local cache, you can run out of space. That's why it reports disk usage before each run. The safest way to avoid that on big models, is to run one plan per model, i.e. `models` list in JSON configuration should have a single object.
* Don't forget to escape `"` in your `fixed_arguments`, like `--endpoint \"/v1/chat/completions\"`

### Troubleshooting

`vllm serve` stdout and stderr are redirected to `vllm.log` and `vllm.err`, so you can `tail -f` on it if you want. Same for `benchmark_serving.py` to `bench.log` and `bench.err`

## Usage - Bench_report.html

### Prerequisites

- a `x20` space to store `bench_report.html`, which is generic and the various `.js` files generated from the `.csv` produced by `bencher.py`.

### How-to

`bench_report.html` page is in HTML/JS. You must provide `?run=/path/in/x20/mydata.js` as an argument.

Example:
- `./convert_csv_to_js.py --hardware "TPU v6e" --env-prefix "USE_BATCHED_RPA_KERNEL=1 VLLM_TPU_BUCKET_PADDING_GAP=2048" --max-concurrency --vllm-version 0.26.0 Qwen3-32B_1_synthesis_260804142802.csv --auto-siblings -o /google/data/rw/users/dg/dgouju/Customer/Qwen3_short.js`
- Access with `https://dgouju.users.x20web.corp.google.com/bench_report.html?run=/Customer/Qwen3_short`

To print the page in PDF in Chrome, using A3 page size usually helps keeping the global layout.

---

## Diffusion & Video Extension (`--modality=diffusion`) — Omni-Bench-O-Matic

Extends `bencher.py` from text LLMs to Video & Image Diffusion (**Wan 2.2 T2V/I2V**, **LTX-2**, **FLUX**) on **TPU v6e-8 / v7x-8** vs. **4× NVIDIA B200**.

### Features
- Sweeps `(CFG=1,2) × (Ulysses=1,2,4,8) × (VAE Slicing ON/OFF)` across `1` to `8` chips (`cfg * ulysses <= accel_count`).
- Breaks down **Cold XLA Compile** vs. **Warm Denoising (`s/step`)** vs. **VAE Decode** overhead (`b/570096192`).
- Generates a sorted CSV and an executive HTML TCO report (`diffusion_bench_report.html`) comparing **`clips/hr`** and **`$/1,000 clips`** across TPU v6e-8 Spot, TPU v6e-8 3yr CUD, TPU v7x-8, and 4× NVIDIA B200.

### Quick Start
```bash
# Run all text-LLM + diffusion unit tests
python3 -m unittest bencher_test.py diffusion_bench_test.py -v

# Run a Wan 2.2 14B CFG x Ulysses sweep & generate executive HTML TCO report
python3 bencher.py -c bencher_diffusion.json --modality=diffusion --simulate --output-dir ./out
```

### Live Cloud TPU `v6e-1` Hardware Verification & Results
Verified live (`--modality=diffusion` without `--simulate`) against a compiled TorchTPU `v6e-1` server (`europe-west4-a`, `libtpu 0.0.50`, `torch 2.14.0+cpu`):

```bash
sudo docker run --rm --privileged --net=host \
  -v ~/omni-bench-o-matic:/workspace/omni-bench-o-matic \
  -w /workspace/omni-bench-o-matic \
  us-docker.pkg.dev/ml-oss-artifacts-published/torch-tpu-public-release-container/torch-tpu:latest \
  python3 verify_omnibench_on_tpu.py
```

Observed output on `v6e-1`:
```text
Setting libtpu version to: 0.0.50
PyTorch: 2.14.0+cpu | Accelerator available: True | Device count: 1
Wrote 2 diffusion benchmark rows to /tmp/.../diffusion_live_v6e1.csv
Generated Executive HTML TCO Report at /tmp/.../live_report.html
Wan2.2-T2V-14B-Diffusers,TPU v6e-8 Spot,1,720p_16_9,49,10,1,1,True,0.8,0.01,0.0,0.002475,36000.0,0.1,42.5,0.992
Wan2.2-T2V-14B-Diffusers,TPU v6e-8 Spot,1,480p_16_9,49,10,1,1,True,0.17,0.01,0.0,0.001807,36000.0,0.1,42.5,0.992
ALL_OMNIBENCH_TPU_CHECKS_PASSED
```
