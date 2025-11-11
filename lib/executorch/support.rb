# frozen_string_literal: true

module ExecuTorch
  module Support
    module_function

    def value(hash, key, default: :__missing__)
      unless hash.respond_to?(:key?)
        raise LoaderError, "expected a hash-like structure while reading '#{key}'"
      end
      return convert(hash[key]) if hash.key?(key)

      string_key = key.to_s
      return convert(hash[string_key]) if hash.key?(string_key)

      symbol_key = key.to_sym
      return convert(hash[symbol_key]) if hash.key?(symbol_key)

      return default unless default.equal?(:__missing__)

      raise LoaderError, "missing required key '#{key}'"
    end

    def array_of(hash, key)
      Array(value(hash, key, default: [])).map do |entry|
        unless entry.is_a?(Hash)
          raise LoaderError, "expected entries for '#{key}' to be hashes"
        end
        entry
      end
    end

    def convert(value)
      return value unless value.is_a?(Hash)
      value
    end
  end
end
