# frozen_string_literal: true

require "rake/testtask"
require "rbconfig"

EXT_DIR = File.expand_path("ext/executorch_native", __dir__)
MAKE = RbConfig::CONFIG["MAKE"] || "make"

Rake::TestTask.new do |t|
  t.libs << "test"
  t.test_files = FileList["test/**/*_test.rb", "test/**/test_*.rb"]
end

desc "Compile the native ExecuTorch extension"
task :compile do
  Dir.chdir(EXT_DIR) do
    sh RbConfig.ruby, "extconf.rb"
    sh MAKE
  end
end

task default: :test
