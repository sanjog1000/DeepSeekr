# Optional Colab CUDA build

Check the allocated GPU and available toolkit before configuring a build.

```sh
nvidia-smi
nvcc --version
```

The retained native tests used a Tesla T4 with CUDA 13.0.88. Use a toolkit
and host compiler that support the chosen architecture. The example below
targets SM75. Change the architecture deliberately for another GPU and verify
the native backend in the configure and build output.

```sh
apt-get update
apt-get install -y cmake build-essential pkg-config libcurl4-openssl-dev libssl-dev
cmake -S . -B .build/cuda -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DENABLE_NATIVE_SIMD=ON
cmake --build .build/cuda --parallel 8
ctest --test-dir .build/cuda --output-on-failure
```

Check that CMake is at least version 3.21. A missing or unusable CUDA
compiler can lead to a CPU-stub build. Use a fresh build directory to switch
toolchains and follow the [execution policy guide](docs/EXECUTION_POLICY.md)
to qualify a native application route.

## Optional embedding server for the interactive CLI

The CLI can use the Qwen embedding server over loopback. Its dependencies
are separate from the CUDA search toolkit and the web gateway's pinned
MiniLM encoder. Install a PyTorch build compatible with the runtime.

```sh
python -m pip install -r scripts/requirements.txt
python scripts/embedding_server.py \
  --model Qwen/Qwen3-Embedding-0.6B --device cuda --dtype float16 --batch-size 2
```

The server attempts FlashAttention 2 and falls back to standard attention.
Use the smaller FP16 model on a 16 GB T4. Its embeddings have 1,024
dimensions. Keep document and query embedding configurations consistent.

```sh
./.build/cuda/search_engine state/rfc http://127.0.0.1:8000/embed
```

The bundled snapshot is lexical and can be used without starting the encoder.
The CLI can initiate an external crawl of its compiled-in Wikipedia seed
if started without complete state, or when given `:crawl`. Use the
[authorized offline acquisition workflow](docs/CRAWLING_INDEXING.md) when a
specific origin has been approved. For the offline web app use the
[README instructions](README.md). Use the [benchmark guide](BENCHMARKING.md)
for native timings.
