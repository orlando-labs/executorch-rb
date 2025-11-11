# frozen_string_literal: true

require_relative "lib/executorch/version"

Gem::Specification.new do |spec|
  spec.name          = "executorch"
  spec.version       = ExecuTorch::VERSION
  spec.authors       = ["ExecuTorch Ruby Maintainers"]
  spec.email         = ["opensource@executorch.dev"]

  spec.summary       = "Pure Ruby runtime for ExecuTorch models"
  spec.description   = "ExecuTorch for Ruby provides a lightweight tensor runtime, operator registry, and model loader capable of executing portable ExecuTorch graphs without native dependencies."
  spec.homepage      = "https://github.com/slowpilot/executorch-rb"
  spec.license       = "MIT"

  spec.metadata["homepage_uri"] = spec.homepage
  spec.metadata["source_code_uri"] = spec.homepage
  spec.metadata["changelog_uri"] = "#{spec.homepage}/blob/main/CHANGELOG.md"

  spec.required_ruby_version = ">= 3.0"

  spec.files = Dir.glob("lib/**/*", File::FNM_DOTMATCH).reject { |f| File.directory?(f) }
  spec.files += %w[README.md LICENSE Gemfile Rakefile CHANGELOG.md]
  spec.files += Dir.glob("test/**/*", File::FNM_DOTMATCH).reject { |f| File.directory?(f) }
  spec.files += Dir.glob("ext/**/*", File::FNM_DOTMATCH).reject { |f| File.directory?(f) }
  spec.files << "exe/executorch"

  spec.bindir        = "exe"
  spec.executables   = ["executorch"]
  spec.require_paths = ["lib"]

  spec.extensions = ["ext/executorch_native/extconf.rb"]

  spec.add_development_dependency "minitest", "~> 5.20"
  spec.add_development_dependency "rake", "~> 13.2"
end
