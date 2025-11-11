# frozen_string_literal: true

require "json"

module ExecuTorch
  module Loader
    module_function

    def load_file(path)
      json = File.binread(path)
      load_buffer(json, origin: path)
    rescue Errno::ENOENT => e
      raise LoaderError, "unable to read ExecuTorch program at '#{path}': #{e.message}"
    end

    def load_buffer(buffer, origin: nil)
      payload = buffer.is_a?(String) ? JSON.parse(buffer) : buffer
      unless payload.is_a?(Hash)
        raise LoaderError, "ExecuTorch program payload must be a JSON object"
      end
      Program.from_hash(payload, origin: origin)
    rescue JSON::ParserError => e
      raise LoaderError, "ExecuTorch program JSON is invalid: #{e.message}"
    end

    def load_io(io, origin: nil)
      load_buffer(io.read, origin: origin)
    end
  end
end
