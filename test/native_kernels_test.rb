# frozen_string_literal: true

require "test_helper"

class NativeKernelsTest < Minitest::Test
  def test_conv2d_with_bias_and_dilation_defaults
    input = ExecuTorch.tensor([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], dtype: :float32)
    weight = ExecuTorch.tensor([[[[1, 0], [0, -1]]]])
    bias = ExecuTorch.tensor([1.0])

    output = input.conv2d(weight, bias, strides: [1, 1], pads: [0, 0], dilations: [1, 1])

    assert_equal [1, 1, 2, 2], output.shape
    expected = [[[[-3.0, -3.0], [-3.0, -3.0]]]]
    assert_in_delta expected.dig(0, 0, 0, 0), output.to_a.dig(0, 0, 0, 0), 1e-6
    assert_equal expected, output.to_a
  end

  def test_maxpool2d
    input = ExecuTorch.tensor([[[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]]])
    output = input.maxpool2d(kernel: [2, 2], strides: [2, 2], pads: [0, 0])

    assert_equal [1, 1, 2, 2], output.shape
    assert_equal [[[[6.0, 8.0], [14.0, 16.0]]]], output.to_a
  end

  def test_quantized_add_class_method
    a = ExecuTorch.tensor([12], dtype: :int32)
    b = ExecuTorch.tensor([7], dtype: :int32)

    result = ExecuTorch::Tensor.quantized_add(
      a,
      b,
      scale_a: 0.1,
      zero_point_a: 10,
      scale_b: 0.2,
      zero_point_b: 5,
      scale_out: 0.1,
      zero_point_out: 8,
    )

    assert_equal [1], result.shape
    assert_equal [14], result.to_a
  end

  def test_quantized_add_kernel_registration
    a = ExecuTorch.tensor([12], dtype: :int32)
    b = ExecuTorch.tensor([7], dtype: :int32)
    attrs = {
      scale_a: 0.1,
      zero_point_a: 10,
      scale_b: 0.2,
      zero_point_b: 5,
      scale_out: 0.1,
      zero_point_out: 8,
    }

    result = ExecuTorch::Kernels.call(:quantized_add, [a, b], attrs)
    assert_equal [14], result.to_a
  end
end
