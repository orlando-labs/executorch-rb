# frozen_string_literal: true

module ExecuTorch
  class Graph
    Node = Struct.new(:name, :operator, :inputs, :outputs, :attrs, keyword_init: true) do
      def self.from_hash(payload)
        name = fetch_value(payload, :name, default: nil)
        operator = fetch_value(payload, :op)
        inputs = Array(fetch_value(payload, :inputs, default: [])).map(&:to_s)
        outputs = Array(fetch_value(payload, :outputs, default: [])).map(&:to_s)
        attrs = fetch_value(payload, :attrs, default: {})
        new(
          name: name || operator,
          operator: operator.to_s,
          inputs: inputs.freeze,
          outputs: outputs.freeze,
          attrs: stringify_keys(attrs),
        )
      end

      def self.fetch_value(payload, key, default: :__missing__)
        if payload.key?(key)
          payload[key]
        elsif payload.key?(key.to_s)
          payload[key.to_s]
        elsif payload.key?(key.to_sym)
          payload[key.to_sym]
        elsif default.equal?(:__missing__)
          raise LoaderError, "node is missing '#{key}'"
        else
          default
        end
      end

      def self.stringify_keys(attrs)
        unless attrs.is_a?(Hash)
          raise LoaderError, "node attrs must be a hash"
        end
        attrs.each_with_object({}) do |(key, value), memo|
          memo[key.to_s] = value
        end
      end
    end

    attr_reader :nodes

    def initialize(nodes)
      @nodes = nodes.freeze
    end

    def self.from_payload(node_payload)
      nodes = Array(node_payload).map do |node|
        unless node.is_a?(Hash)
          raise LoaderError, "graph nodes must be hashes"
        end
        Node.from_hash(node)
      end
      new(nodes)
    end

    def execute(context)
      @nodes.each do |node|
        inputs = node.inputs.map do |name|
          context.fetch(name) { raise KernelError, "tensor '#{name}' missing for node '#{node.name}'" }
        end
        result = Kernels.call(node.operator, inputs, node.attrs)
        assign_outputs(context, node, result)
      end
      context
    end

    private

    def assign_outputs(context, node, result)
      outputs = node.outputs
      case outputs.length
      when 0
        return
      when 1
        context[outputs.first] = coerce_tensor(result, node)
      else
        tensors = normalize_multi_output(result, outputs.length, node)
        outputs.each_with_index do |name, idx|
          context[name] = tensors[idx]
        end
      end
    end

    def coerce_tensor(value, node)
      case value
      when Tensor
        value
      when Array
        if value.length == 1 && value.first.is_a?(Tensor)
          value.first
        else
          Tensor.wrap(value)
        end
      else
        Tensor.wrap(value)
      end
    rescue Error => e
      raise KernelError, "kernel '#{node.operator}' produced invalid output: #{e.message}"
    end

    def normalize_multi_output(result, expected, node)
      values =
        case result
        when Array
          result
        when Hash
          node.outputs.map do |name|
            unless result.key?(name)
              raise KernelError, "kernel '#{node.operator}' did not provide output '#{name}'"
            end
            result[name]
          end
        else
          raise KernelError, "kernel '#{node.operator}' must return #{expected} tensors, got #{result.class}"
        end
      raise KernelError, "kernel '#{node.operator}' returned #{values.length} tensors, expected #{expected}" unless values.length == expected
      values.map do |value|
        value.is_a?(Tensor) ? value : Tensor.wrap(value)
      end
    rescue Error => e
      raise KernelError, "kernel '#{node.operator}' produced invalid output: #{e.message}"
    end
  end
end
