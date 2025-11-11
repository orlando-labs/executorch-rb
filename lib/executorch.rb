# frozen_string_literal: true

require "json"

require_relative "executorch/version"
require_relative "executorch/error"
require_relative "executorch/support"
require_relative "executorch/native"
require_relative "executorch/tensor"
require_relative "executorch/kernels"
require_relative "executorch/graph"
require_relative "executorch/method"
require_relative "executorch/program"
require_relative "executorch/loader"
require_relative "executorch/runtime"

module ExecuTorch
  class << self
    # Loads an ExecuTorch program definition.
    def load(source)
      runtime.load_program(source)
    end

    # Returns the memoized runtime singleton.
    def runtime
      Runtime.get
    end

    # Builds a tensor from nested Ruby arrays.
    def tensor(data, dtype: :float32)
      Tensor.wrap(data, dtype: dtype)
    end

    # Registers a custom kernel at runtime.
    def register_kernel(name, &block)
      Kernels.register(name, &block)
    end
  end
end
