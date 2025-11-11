# ExecuTorch Ruby

ExecuTorch Ruby is a native-backed port of the [ExecuTorch](https://github.com/pytorch/executorch) portable runtime.
It mirrors the ergonomics of the Python runtime (`Runtime`, `Program`, `Method`, `BackendRegistry`, `OperatorRegistry`)
while keeping the execution core (tensor math and kernels) inside a high-performance C++17 extension.
Models exported by `python-executorch` can be executed directly by feeding the JSON description into this gem.

## Features

- `ExecuTorch::Runtime` singleton with backend/operator registries just like the Python API.
- Native tensors (`ExecuTorch::Tensor`) implementing linear algebra, activation functions, softmax, matmul, etc.
- High-performance kernels for `linear`, `conv2d`, `maxpool2d`, reductions, and a quantized add primitive.
- JSON loader compatible with ExecuTorch’s bundled-program schema.
- CLI runner (`exe/executorch`) for inspecting method names and executing graphs from the terminal.
- Pure-Ruby graph executor so custom kernels can still be registered without touching C++.

## Installation

Until the gem is published to RubyGems, point Bundler at the local checkout:

```ruby
gem "executorch", path: "path/to/executorch-rb"
```

Then install and compile the native extension:

```shell
bundle install
bundle exec rake compile # builds ext/executorch_native
```

Once the gem is public you can simply run:

```shell
gem install executorch
```

> The extension compiles on first `require "executorch"` if no shared library is found, but explicit compilation keeps
> build artifacts deterministic (mirrors ruby native gem guidelines).

## Native extension

The tensor math and kernel primitives are implemented in `ext/executorch_native` using C++17.
To rebuild manually:

```shell
cd ext/executorch_native
ruby extconf.rb
make
# the compiled bundle lives under ext/executorch_native and is required via lib/executorch/native.rb
```

You will need a C++17 toolchain (clang or gcc) and `make`. On macOS the system clang is sufficient.

## Interop with python-executorch

The Ruby runtime understands the same JSON emitted by the Python reference implementation’s portable backend.
You can export a model in Python and run it in Ruby:

```python
# python
from executorch.runtime import Runtime
program = Runtime.get().load_program("model.pte")
with open("model.json", "w") as f:
    f.write(program.to_json())
```

```ruby
# ruby
require "executorch"
program = ExecuTorch.load("model.json")
forward = program.load_method("forward")
outputs = forward.execute(ExecuTorch.tensor([[0.1, 0.2, 0.3, 0.4]]))
puts outputs.first.to_a.inspect
```

## Program format

The Ruby runtime expects the JSON schema below (mirrors the shape used by the Python repo's portable extension):

```json
{
  "name": "demo",
  "version": 1,
  "methods": [
    {
      "name": "forward",
      "inputs": [{ "name": "x", "dtype": "float32", "shape": [1, 4] }],
      "outputs": [{ "name": "logits", "dtype": "float32", "shape": [1, 2] }],
      "constants": {
        "weight": { "dtype": "float32", "shape": [2, 4], "data": [/* row major */] }
      },
      "nodes": [
        { "op": "linear", "inputs": ["x", "weight"], "outputs": ["hidden"], "attrs": { "activation": "relu" } },
        { "op": "softmax", "inputs": ["hidden"], "outputs": ["logits"], "attrs": { "axis": -1 } }
      ]
    }
  ]
}
```

Each node references a kernel provided by `ExecuTorch::Kernels`. The default registry ships with dense linear
algebra primitives (`add`, `matmul`, `relu`, `softmax`, etc.) and you can register custom kernels at runtime
via `ExecuTorch.register_kernel(:my_op) { |inputs, attrs| ... }`.

## Usage

```ruby
require "executorch"

program = ExecuTorch.load("model.json")
method = program.load_method("forward")

x = ExecuTorch.tensor([[0.1, 0.2, 0.3, 0.4]])
outputs = method.execute(x)

puts outputs.first.to_a.inspect
```

Run the same programs from the command line using the bundled executable:

```shell
bin/setup   # installs dependencies
exe/executorch --model test/fixtures/linear.json --method forward --inputs '[ [0.1, 0.2, 0.3, 0.4] ]'
```

Use `exe/executorch --model ... --list-methods` to inspect programs before running them.

## Backend & operator registries

The Python runtime exposes `backend_registry` and `operator_registry`; ExecuTorch Ruby offers the same accessors:

```ruby
runtime = ExecuTorch.runtime
runtime.backend_registry.register("NeonBackend")
puts runtime.backend_registry.registered_backend_names.inspect

runtime.operator_registry.register(:custom_relu) { |inputs, _attrs| inputs.first.relu }
puts runtime.operator_registry.operator_names.size
```

## Development

- Build & test: `bundle exec rake compile test`
- Add or port kernels in `ext/executorch_native/` and expose them through `lib/executorch/kernels.rb`.
- Run lint/formatters of your choice (this repo sticks to Ruby defaults and clang-format for the C++ layer).
- The repository already contains `python-executorch` as a sibling checkout for reference when porting APIs.

## Publishing the gem

1. Update `lib/executorch/version.rb` and `CHANGELOG.md`.
2. Run `bundle exec rake compile test`.
3. Build the package: `gem build executorch.gemspec`.
4. Push to RubyGems: `gem push executorch-<version>.gem`.
5. Tag the release in git for parity with the upstream Python release cadence.

## License

ExecuTorch Ruby is released under the MIT license. See `LICENSE` for details.
