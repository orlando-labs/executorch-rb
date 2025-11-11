# frozen_string_literal: true

module ExecuTorch
  class ParameterSpec
    attr_reader :name, :dtype, :shape, :doc

    def initialize(name:, dtype: nil, shape: nil, doc: nil)
      @name = name.to_s
      @dtype = dtype&.to_sym
      @shape = shape&.map(&:to_i)&.freeze
      @doc = doc
    end

    def coerce(value)
      tensor =
        case value
        when Tensor
          value
        when Numeric, Array, Hash
          Tensor.wrap(value, dtype: dtype)
        else
          raise LoaderError, "unsupported input value '#{value.inspect}' for '#{name}'"
        end
      enforce_shape(tensor)
      tensor
    end

    private

    def enforce_shape(tensor)
      return unless shape && !shape.empty?
      return if tensor.shape == shape

      raise ShapeError, "expected #{name} to have shape #{shape.inspect}, got #{tensor.shape.inspect}"
    end
  end

  class MethodMetadata
    attr_reader :name, :inputs, :outputs, :doc

    def initialize(name:, inputs:, outputs:, doc: nil)
      @name = name
      @inputs = inputs
      @outputs = outputs
      @doc = doc
    end

    def to_h
      {
        name: name,
        inputs: inputs.map { |param| { name: param.name, dtype: param.dtype, shape: param.shape } },
        outputs: outputs.map { |param| { name: param.name, dtype: param.dtype, shape: param.shape } },
        doc: doc,
      }
    end
  end

  class MethodDefinition
    attr_reader :name, :inputs, :outputs, :graph, :constants, :metadata

    def self.from_hash(payload)
      name = Support.value(payload, :name)
      inputs = build_parameters(Support.value(payload, :inputs, default: []))
      outputs = build_parameters(Support.value(payload, :outputs, default: []))
      graph = Graph.from_payload(Support.value(payload, :nodes, default: []))
      constants = build_constants(Support.value(payload, :constants, default: {}))
      metadata = MethodMetadata.new(name: name, inputs: inputs, outputs: outputs, doc: payload["doc"] || payload[:doc])
      new(name: name, inputs: inputs, outputs: outputs, graph: graph, constants: constants, metadata: metadata)
    end

    def self.build_parameters(entries)
      Array(entries).map do |entry|
        unless entry.is_a?(Hash)
          raise LoaderError, "method parameter entries must be hashes"
        end
        ParameterSpec.new(
          name: Support.value(entry, :name),
          dtype: Support.value(entry, :dtype, default: nil),
          shape: Support.value(entry, :shape, default: nil),
          doc: Support.value(entry, :doc, default: nil),
        )
      end
    end

    def self.build_constants(entries)
      entries.each_with_object({}) do |(name, spec), memo|
        memo[name.to_s] = Tensor.wrap(spec)
      rescue Error => e
        raise LoaderError, "invalid tensor for constant '#{name}': #{e.message}"
      end
    end

    def initialize(name:, inputs:, outputs:, graph:, constants:, metadata:)
      @name = name
      @inputs = inputs.freeze
      @outputs = outputs.freeze
      @graph = graph
      @constants = constants.freeze
      @metadata = metadata
    end
  end

  class Method
    attr_reader :definition

    def initialize(definition)
      @definition = definition
    end

    def execute(*arguments)
      arguments = normalize_arguments(arguments)
      context = {}
      assign_inputs(context, arguments)
      assign_constants(context)
      definition.graph.execute(context)
      fetch_outputs(context)
    end

    alias call execute

    def metadata
      definition.metadata
    end

    private

    def normalize_arguments(arguments)
      return [] if arguments.empty?
      if arguments.length == 1 && arguments.first.is_a?(Array)
        arguments.first
      else
        arguments
      end
    end

    def assign_inputs(context, arguments)
      unless arguments.length == definition.inputs.length
        raise LoaderError, "method '#{definition.name}' expects #{definition.inputs.length} inputs, got #{arguments.length}"
      end
      definition.inputs.each_with_index do |param, index|
        context[param.name] = param.coerce(arguments[index])
      end
    end

    def assign_constants(context)
      definition.constants.each do |name, tensor|
        context[name] = tensor
      end
    end

    def fetch_outputs(context)
      definition.outputs.map do |param|
        tensor = context.fetch(param.name) { raise KernelError, "method '#{definition.name}' did not produce '#{param.name}'" }
        tensor.is_a?(Tensor) ? tensor : Tensor.wrap(tensor)
      end
    end
  end
end
