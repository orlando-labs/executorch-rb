# frozen_string_literal: true

require "pathname"

module ExecuTorch
  class BackendRegistry
    DEFAULT = { "PortableBackend" => true }.freeze

    def initialize(backends: DEFAULT.dup)
      @backends = backends
    end

    def register(name, available: true)
      @backends[name.to_s] = available
    end

    def registered_backend_names
      @backends.select { |_name, available| available }.keys.sort
    end

    def available?(name)
      @backends.fetch(name.to_s, false)
    end

    alias is_available? available?
  end

  class OperatorRegistry
    def initialize(source = Kernels)
      @source = source
    end

    def operator_names
      @source.registry.keys.map(&:to_s).sort
    end

    def register(name, &block)
      @source.register(name, &block)
    end
  end

  class Runtime
    attr_reader :backend_registry, :operator_registry

    class << self
      def get
        @instance ||= new
      end
    end

    def initialize
      @backend_registry = BackendRegistry.new
      @operator_registry = OperatorRegistry.new
    end

    def load_program(source)
      case source
      when Program
        source
      when Hash
        Program.from_hash(source)
      when IO, StringIO
        Loader.load_io(source)
      when Pathname
        Loader.load_file(source.to_path)
      when String
        if File.file?(source)
          Loader.load_file(source)
        else
          Loader.load_buffer(source)
        end
      else
        raise LoaderError, "unsupported program source: #{source.class}"
      end
    end
  end
end
