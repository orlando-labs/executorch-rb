# frozen_string_literal: true

module ExecuTorch
  class Error < StandardError; end
  class ShapeError < Error; end
  class KernelError < Error; end
  class LoaderError < Error; end
end
