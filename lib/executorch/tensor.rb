# frozen_string_literal: true

# Tensor implementation lives inside the native extension. This file simply
# keeps the constant defined so other Ruby files can rely on `ExecuTorch::Tensor`.
module ExecuTorch
  Tensor.const_set(:SUPPORTED_DTYPES, Tensor.supported_dtypes.freeze) unless Tensor.const_defined?(:SUPPORTED_DTYPES)
end
