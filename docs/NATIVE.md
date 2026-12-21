# Native LLMIntent 1.19.0rc3

Rust applications, C++17 applications and the `llmintent-engine` executable run locally without Python, PyTorch, a service or a model download. C++ links to the Rust shared library through a C ABI. All three interfaces use the same decoder, tokenizer and intervention logic.

## Build or install

Prebuilt SDKs are available as **Native SDK** workflow artifacts on [GitHub Actions](https://github.com/ehallford11714/llmintent/actions/workflows/native.yml). Select the run for your commit. Artifacts include the executable, C and C++ headers, shared library, CMake package and Windows import library where applicable. After extracting a ZIP on Unix, run `chmod +x bin/llmintent-engine` if needed. Use the matching architecture.

| Target | Build environment |
| --- | --- |
| Linux x86-64 and ARM64 | Ubuntu 24.04 in CI. On Debian, Ubuntu or WSL install build-essential, cmake and a current stable Rust toolchain. Build locally on older glibc systems. |
| Windows x64 | Rust MSVC, Visual Studio C++ Build Tools with Windows SDK, CMake 3.20+ |
| macOS ARM64 | Rust, Xcode command line tools and CMake. GPU availability depends on the OpenCL driver. |

Other OS and CPU combinations require local testing. For source builds use current stable Rust (crate MSRV 1.88) and a system linker. The first build may fetch the locked dependency set from crates.io. Run `cargo fetch --locked` in the crate directory before building offline. Set `CARGO_NET_OFFLINE=true` for a cached build.

From the repository root, build the executable and Rust library with Cargo.

```sh
cd src/llmintent/native
cargo build --release --locked
cargo test --release --locked
cargo run --release --locked --example intervene
target/release/llmintent-engine devices
```

To install the C++ SDK and executable, run these commands from the repository root.

```sh
cmake -S src/llmintent/native -B sdk-build -DCMAKE_BUILD_TYPE=Release
cmake --build sdk-build --config Release
ctest --test-dir sdk-build -C Release --output-on-failure
cmake --install sdk-build --config Release --prefix native-sdk
```

## Run a checkpoint

Use a local directory containing `config.json`, `model.safetensors` or `model.safetensors.index.json` and its shards, plus `tokenizer.json` for text. Use UTF-8 paths. Weights can be F32, F16 or BF16. The engine expands weights to F32, which can require several times the checkpoint size in host memory during loading. No weights are bundled.

Supported layouts are GPT-2 with learned positions and gelu_new, and dense Llama, Qwen2 (including compatible Qwen2.5) and Qwen3 with SiLU, full attention and standard unscaled RoPE. The latter support grouped query attention and Qwen3 Q/K normalization. Quantized weights, GGUF, mixture-of-experts, sliding attention, scaled RoPE and arbitrary model code are outside this release. The model catalogue includes entries for other LLMIntent backends. A catalogue entry alone does not indicate native compatibility.

```sh
echo '{"text":"The capital of France is","max_new_tokens":4}' | llmintent-engine run /models/gpt2 cpu
echo '{"text":"I hear a song"}' | llmintent-engine call li_compile
```

In PowerShell, run the executable directly from an extracted SDK.

```powershell
.\bin\llmintent-engine.exe devices
'{"text":"The capital of France is","max_new_tokens":4,"repetition_penalty":1.1}' | .\bin\llmintent-engine.exe run C:\models\qwen gpu:0
```

Send one JSON object per line to `run`. The process reuses the weights and starts each request with an empty KV cache. Input text is encoded as given without automatically adding BOS or a chat template. Pass explicit token IDs for exact prompt formatting. Invalid requests produce a diagnostic and nonzero CLI exit. Library calls report errors and allow subsequent requests.

### Device selection

* `cpu` is the default. No GPU or OpenCL runtime is needed.
* `gpu` selects the first OpenCL GPU. Use `gpu:N` to select a device listed by `devices`. Install the vendor's OpenCL runtime and driver. Explicit GPU requests fail when the requested device or allocation is unavailable.
* `auto` tries the first GPU and reports the reason for a fallback to CPU if initialization fails. A later allocation failure is returned to the caller.

GPU mode keeps projection weights in device memory. OpenCL runs attention projections, MLP projections and the vocabulary readout. Embedding lookup, normalization, attention softmax and mixing, cache management and interventions run on the CPU. Each projection transfers inputs and outputs. On short prompts and systems with high driver overhead, CPU can be faster. Inspect `model.compute` for the backend, GPU name, cumulative kernel dispatch count and fallback reason.

## Rust

Add `llmintent-native = { path = "../llmintent/src/llmintent/native" }` under your project's Cargo dependencies. Adjust the path to the crate.

```rust
use llmintent_native::{Model, Request, Site};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::load("/models/gpt2", "auto")?;
    let mut request = Request::prompt("The capital of France is");
    request.max_new_tokens = 4;
    request.capture.push(Site::last(0, "resid_post"));
    println!("{}", model.run(&request)?);
    Ok(())
}
```

Use `Model::execute` with a serde_json value for the same operations as the CLI. Typed APIs include `encode`, `decode`, `run`, `experiment`, `graph` and `scan`. Use `Compute::new("gpu")?.readout(&state, &weights)?` for a standalone F32 output projection. The original F64 numerical functions continue to run on CPU.

## C++17

Configure your project with `-DCMAKE_PREFIX_PATH=/absolute/path/to/native-sdk`. Use the installed CMake target. On Windows place the DLL beside the executable or add the SDK bin directory to PATH.

```cmake
cmake_minimum_required(VERSION 3.20)
project(inspect LANGUAGES CXX)
find_package(llmintent CONFIG REQUIRED)
add_executable(inspect main.cpp)
target_link_libraries(inspect PRIVATE llmintent::native)
```

```cpp
#include <llmintent.hpp>
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    llmintent::Model model(argv[1], "auto");
    std::cout << model.info() << '\n';
    std::cout << model.run(R"({"text":"I hear music","capture":[{"layer":0,"site":"pattern","head":0}]})") << '\n';
    std::cout << model.generate({1,2,3}, 4) << '\n';
    std::cout << llmintent::call_tool("li_compile", R"({"text":"I hear music"})") << '\n';
}
```

The move-only Model owns the native handle. Calls on one handle are serialized. The C API in `llmintent.h` requires callers to release output and diagnostic strings with `li_string_free` and to release a model once after its last call. Rust and C++ `call_tool` now take the tool name and JSON arguments. Remove the interpreter argument used in rc2. The legacy C function ignores its reserved first parameter.

## Requests and measurements

Provide one of `text` or `token_ids`. `top_k` sets the number of reported predictions. `target` requests a particular token's logit and probability. `logits`, `hidden` and `lens` enable full last-prompt logits, the final normalized hidden state and per-block predictions through the final norm and output head. Entropy is in nats. `max_new_tokens` enables greedy continuation with a KV cache. The default penalty is 1. Set `repetition_penalty` explicitly to reproduce a checkpoint's greedy repetition adjustment. The engine does not import sampling defaults from generation_config.json. Reported prompt scores are unadjusted.

```json
{
  "token_ids": [1, 2, 3],
  "capture": [{"layer": 0, "site": "z", "head": 0}],
  "edits": [{"op": "ablate", "at": {"layer": 0, "site": "z", "head": 0}}],
  "lens": true
}
```

Positions and layer, head and feature indices start at zero. Negative positions count from the end of the prompt. The default position is -1. Edits apply once at that prompt position in listed order, before capture. A head selects one contiguous head slice. `indices` selects features within that slice or within the full site when no head is given.

| Site | Contents |
| --- | --- |
| resid_pre, resid_mid, resid_post | Block input, residual after attention and block output |
| q, k, v | Queries and keys after positional rotation where applicable, and values. Keys and values use KV head indices. |
| pattern | Attention probabilities through the current position, one row per head |
| z | Per-head weighted values before output projection |
| attn_out | Projected attention update |
| mlp, mlp_out | Activated intermediate neurons and projected MLP update |

Edit operations are `ablate`, `scale`, `steer`, `project` and `patch`. Supply a full site or head vector in `values` for steering, projection and patching. An optional `coefficient` scales a steering vector, projection removal or scale edit. Patching replaces the selected entries. Pattern edits are applied literally without renormalization.

### Controlled patch and localization

```json
{
  "op": "experiment",
  "clean": {"token_ids": [1, 2, 3]},
  "corrupt": {"token_ids": [1, 4, 3]},
  "target": 5,
  "sites": [{"layer": 0, "site": "z", "head": 0}]
}
```

The experiment runs both prompts, applies a recipient-to-self control, then transfers all named donor activations to the recipient together. Delta is the change in target logit relative to the corrupt run. Recovery divides delta by the clean-minus-corrupt gap and is null near zero. Use `"op":"scan"` with the same inputs to rank individual interventions by absolute logit change. Each scan adds the clean-minus-corrupt direction times `coefficient` (default 1) independently. `{"op":"graph"}` returns the decoder dataflow. Additional operations are `info`, `encode` with text and `decode` with token_ids.

## Tool coverage and testing

`li_mcp_catalog` lists the standalone tools. They include status, hardware, registry, intent compilation, region mapping, clause trajectories, F32 readout and model requests. `li_run` accepts `directory`, `device` and `request`. `li_readout` takes a flat state and flat row-major [vocab, hidden] weights. Native anatomy and trajectory results describe the lexical atlas. They are separate from measured model activations. Python-only research pipelines, third-party adapters and the full Python MCP server remain separate. Unsupported native tool names return an error.

Set `LLMINTENT_TEST_GPU=1` to require hardware parity in Cargo tests. For an independent reference check, install the Python test dependencies and a Transformers version with Qwen3 support, then run `python scripts/check_native_models.py /path/to/llmintent-engine`. Supply local checkpoint directories and `--device gpu` for hardware comparisons. The comparison script is optional and runs outside the engine.
