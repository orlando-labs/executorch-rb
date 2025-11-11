# frozen_string_literal: true

require "test_helper"

class RuntimeTest < Minitest::Test
  def test_singleton_and_registries
    runtime = ExecuTorch.runtime
    assert_same runtime, ExecuTorch.runtime

    backends = runtime.backend_registry.registered_backend_names
    assert_includes backends, "PortableBackend"
    assert runtime.backend_registry.available?("PortableBackend")

    operators = runtime.operator_registry.operator_names
    assert_includes operators, "add"
  end

  def test_backend_registration
    runtime = ExecuTorch.runtime
    runtime.backend_registry.register("Neon", available: true)
    assert runtime.backend_registry.available?("Neon")
  end

  def test_operator_registration
    runtime = ExecuTorch.runtime
    runtime.operator_registry.register(:custom_noop) { |inputs, _attrs| inputs.first }
    assert_includes runtime.operator_registry.operator_names, "custom_noop"
  ensure
    ExecuTorch::Kernels.registry.delete(:custom_noop)
  end
end
