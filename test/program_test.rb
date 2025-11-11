# frozen_string_literal: true

require "test_helper"

class ProgramTest < Minitest::Test
  FIXTURE = File.expand_path("fixtures/linear.json", __dir__)

  def test_load_program_from_file
    program = ExecuTorch.load(FIXTURE)
    assert_equal %w[forward], program.method_names
  end

  def test_execute_forward_method
    program = ExecuTorch.load(FIXTURE)
    method = program.load_method("forward")
    outputs = method.execute([ExecuTorch.tensor([[0.1, 0.2, 0.3, 0.4]])])
    assert_equal 1, outputs.length
    values = outputs.first.to_a.first
    assert_in_delta 0.5339476914, values[0], 1e-6
    assert_in_delta 0.4660523085, values[1], 1e-6
  end

  def test_metadata_contains_parameter_info
    program = ExecuTorch.load(FIXTURE)
    meta = program.metadata("forward")
    assert_equal "forward", meta.name
    assert_equal "x", meta.inputs.first.name
    assert_equal [1, 4], meta.inputs.first.shape
  end

  def test_runtime_loads_from_json_string
    json = File.read(FIXTURE)
    program = ExecuTorch.runtime.load_program(json)
    assert_kind_of ExecuTorch::Program, program
  end
end
