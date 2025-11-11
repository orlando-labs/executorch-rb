# frozen_string_literal: true

module ExecuTorch
  module Kernels
    module_function

    def register(name, &block)
      raise KernelError, "kernel block required" unless block
      registry[normalize(name)] = block
    end

    def fetch(name)
      registry.fetch(normalize(name)) { raise KernelError, "unknown kernel #{name}" }
    end

    def call(name, inputs, attrs)
      fetch(name).call(inputs, attrs)
    end

    def registry
      @registry ||= {}
    end

    def reset!
      @registry = {}
    end

    def normalize(name)
      name.to_s.downcase.to_sym
    end

    def attr_value(attrs, key, default = nil)
      attrs.fetch(key.to_s, attrs.fetch(key.to_sym, default))
    end

    def tensorize(value)
      value.is_a?(Tensor) ? value : Tensor.from_nested_array(value)
    end

    def normalize_pair(value, default_pair, name, required: false)
      candidate = value || default_pair
      if candidate.nil?
        raise KernelError, "#{name} is required" if required
        return default_pair
      end
      array = candidate.is_a?(Array) ? candidate : Array(candidate)
      unless array.length >= 2
        raise KernelError, "#{name} must contain two values"
      end
      [array[0].to_i, array[1].to_i]
    end

    def add_bias(tensor, bias)
      bias_tensor = bias.is_a?(Tensor) ? bias : Tensor.wrap(bias)
      return tensor + bias_tensor if tensor.shape == bias_tensor.shape
      if tensor.rank == 2 && bias_tensor.rank == 1 && tensor.shape.last == bias_tensor.shape.first
        rows = tensor.shape.first
        bias_row = bias_tensor.to_a
        replicated = Array.new(rows) { bias_row.dup }
        expanded = Tensor.from_nested_array(replicated, dtype: bias_tensor.dtype)
        return tensor + expanded
      end
      raise KernelError, "cannot broadcast bias of shape #{bias_tensor.shape.inspect} into #{tensor.shape.inspect}"
    end

    register(:identity) do |inputs, _attrs|
      inputs.first
    end

    register(:add) do |inputs, _attrs|
      inputs.fetch(0) + inputs.fetch(1)
    end

    register(:sub) do |inputs, _attrs|
      inputs.fetch(0) - inputs.fetch(1)
    end

    register(:mul) do |inputs, _attrs|
      inputs.fetch(0) * inputs.fetch(1)
    end

    register(:div) do |inputs, _attrs|
      inputs.fetch(0) / inputs.fetch(1)
    end

    register(:matmul) do |inputs, _attrs|
      inputs.fetch(0).matmul(inputs.fetch(1))
    end

    register(:relu) do |inputs, _attrs|
      inputs.fetch(0).relu
    end

    register(:sigmoid) do |inputs, _attrs|
      inputs.fetch(0).sigmoid
    end

    register(:tanh) do |inputs, _attrs|
      inputs.fetch(0).tanh
    end

    register(:softmax) do |inputs, attrs|
      axis = attr_value(attrs, :axis, -1)
      inputs.fetch(0).softmax(axis: axis)
    end

    register(:linear) do |inputs, attrs|
      x = inputs.fetch(0)
      weight = inputs.fetch(1)
      bias = inputs.length > 2 ? inputs[2] : attr_value(attrs, :bias)

      unless weight.rank == 2
        raise KernelError, "linear kernel expects 2D weight"
      end

      y = x.matmul(weight.transpose)
      y = add_bias(y, bias) if bias

      activation = attr_value(attrs, :activation)
      case activation&.to_s
      when "relu"
        y.relu
      when "sigmoid"
        y.sigmoid
      when "tanh"
        y.tanh
      else
        y
      end
    end

    register(:sum) do |inputs, attrs|
      tensor = inputs.fetch(0)
      axis = attr_value(attrs, :axis, nil)
      if axis.nil?
        Tensor.from_nested_array([[tensor.data.sum]])
      else
        reduce_axis(tensor, axis, :sum)
      end
    end

    register(:mean) do |inputs, attrs|
      tensor = inputs.fetch(0)
      axis = attr_value(attrs, :axis, nil)
      if axis.nil?
        Tensor.from_nested_array([[tensor.data.sum / tensor.size]])
      else
        reduce_axis(tensor, axis, :mean)
      end
    end

    register(:conv2d) do |inputs, attrs|
      x = inputs.fetch(0)
      weight = inputs.fetch(1)
      bias = inputs.length > 2 ? inputs[2] : attr_value(attrs, :bias, nil)
      strides = normalize_pair(attr_value(attrs, :strides, nil), [1, 1], "strides")
      pads = normalize_pair(attr_value(attrs, :pads, nil), [0, 0], "pads")
      dilations = normalize_pair(attr_value(attrs, :dilations, nil), [1, 1], "dilations")
      options = { strides: strides, pads: pads, dilations: dilations }
      x.conv2d(weight, bias, **options)
    end

    register(:maxpool2d) do |inputs, attrs|
      kernel = normalize_pair(attr_value(attrs, :kernel, nil), nil, "kernel", required: true)
      strides = normalize_pair(attr_value(attrs, :strides, nil), kernel, "strides")
      pads = normalize_pair(attr_value(attrs, :pads, nil), [0, 0], "pads")
      inputs.fetch(0).maxpool2d(kernel: kernel, strides: strides, pads: pads)
    end

    register(:quantized_add) do |inputs, attrs|
      required = %i[scale_a zero_point_a scale_b zero_point_b scale_out zero_point_out]
      params = {}
      required.each do |key|
        value = attr_value(attrs, key, nil)
        raise KernelError, "quantized_add missing required attribute '#{key}'" if value.nil?
        params[key] = value
      end
      Tensor.quantized_add(inputs.fetch(0), inputs.fetch(1), **params)
    end

    def reduce_axis(tensor, axis, type)
      ax = axis.negative? ? tensor.rank + axis : axis
      raise ShapeError, "axis #{axis} invalid" unless ax.between?(0, tensor.rank - 1)
      last = tensor.rank - 1
      unless ax == last
        raise KernelError, "reduce currently implemented for last axis only"
      end
      stride = tensor.shape.last
      data = tensor.data.each_slice(stride).map do |slice|
        case type
        when :sum
          slice.sum
        when :mean
          slice.sum / slice.length
        else
          raise KernelError, "unknown reduction #{type}"
        end
      end
      Tensor.wrap(
        {
          dtype: tensor.dtype,
          shape: tensor.shape[0...-1],
          data: data,
        },
      )
    end
    private_class_method :reduce_axis
  end
end
