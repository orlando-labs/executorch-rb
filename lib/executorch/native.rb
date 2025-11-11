# frozen_string_literal: true

native_require = "executorch_native/executorch_native"
ext_build_root = File.expand_path("../../ext", __dir__)
$LOAD_PATH.unshift(ext_build_root) unless $LOAD_PATH.include?(ext_build_root)

begin
  require native_require
rescue LoadError => e
  require "rbconfig"

  ext_dir = File.expand_path("../../ext/executorch_native", __dir__)
  Dir.chdir(ext_dir) do
    system(RbConfig.ruby, "extconf.rb") || raise(LoadError, "failed to run extconf.rb: #{e.message}")
    make = RbConfig::CONFIG["MAKE"] || "make"
    system(make) || raise(LoadError, "failed to compile native extension: #{e.message}")
  end
  require native_require
end
