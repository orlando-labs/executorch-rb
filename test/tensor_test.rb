# frozen_string_literal: true

require "test_helper"

class TensorTest < Minitest::Test
  def test_from_nested_array_and_to_a
    tensor = ExecuTorch::Tensor.from_nested_array([[1, 2], [3, 4]])
    assert_equal [2, 2], tensor.shape
    assert_equal [[1.0, 2.0], [3.0, 4.0]], tensor.to_a
  end

  def test_elementwise_ops
    a = ExecuTorch.tensor([[1, 2], [3, 4]])
    b = ExecuTorch.tensor([[5, 6], [7, 8]])
    assert_equal ExecuTorch.tensor([[6, 8], [10, 12]]), a + b
    assert_equal ExecuTorch.tensor([[4, 4], [4, 4]]), b - a
    assert_equal ExecuTorch.tensor([[5, 12], [21, 32]]), a * b
  end

  def test_matmul
    a = ExecuTorch.tensor([[1, 2], [3, 4]])
    b = ExecuTorch.tensor([[1, 0], [0, 1]])
    assert_equal ExecuTorch.tensor([[1, 2], [3, 4]]), a.matmul(b)
  end

  def test_softmax
    a = ExecuTorch.tensor([[0.0, 0.0]])
    softmax = a.softmax
    assert_in_delta 0.5, softmax.data.first, 1e-6
  end
end
