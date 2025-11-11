# frozen_string_literal: true

require "mkmf"

$CXXFLAGS << " -std=c++17 -O3"
create_makefile("executorch_native/executorch_native")
