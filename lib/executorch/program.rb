# frozen_string_literal: true

module ExecuTorch
  class Program
    attr_reader :name, :version, :origin

    def self.from_hash(payload, origin: nil)
      name = Support.value(payload, :name, default: "ExecuTorchProgram")
      version = Support.value(payload, :version, default: 1).to_i
      method_payloads = Support.value(payload, :methods)
      unless method_payloads.is_a?(Array) && method_payloads.any?
        raise LoaderError, "ExecuTorch program must define at least one method"
      end
      definitions = method_payloads.map do |method_hash|
        unless method_hash.is_a?(Hash)
          raise LoaderError, "method entries must be hashes"
        end
        MethodDefinition.from_hash(method_hash)
      end
      new(name: name, version: version, origin: origin, definitions: definitions)
    end

    def initialize(name:, version:, origin:, definitions: [])
      @name = name
      @version = version
      @origin = origin
      @definitions = {}
      definitions.each do |definition|
        if @definitions.key?(definition.name)
          raise LoaderError, "duplicate method '#{definition.name}'"
        end
        @definitions[definition.name] = definition
      end
      @methods = {}
    end

    def method_names
      @definitions.keys
    end

    def load_method(name)
      definition = @definitions.fetch(name.to_s) { raise LoaderError, "program does not define method '#{name}'" }
      @methods[name.to_s] ||= Method.new(definition)
    end

    def metadata(name)
      definition = @definitions.fetch(name.to_s) { raise LoaderError, "program does not define method '#{name}'" }
      definition.metadata
    end
  end
end
