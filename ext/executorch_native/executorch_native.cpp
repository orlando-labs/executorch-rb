#include <ruby.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

VALUE mExecuTorch = Qnil;
VALUE cTensor = Qnil;

enum class DType { Float32, Float64, Int32, Int64 };

struct TensorData {
  std::vector<double> values;
  std::vector<size_t> shape;
  DType dtype{DType::Float32};

  size_t size() const {
    if (shape.empty()) {
      return 1;
    }
    size_t total = 1;
    for (size_t dim : shape) {
      total *= dim;
    }
    return total;
  }
};

static ID id_dtype;
static ID id_shape;
static ID id_data;
static ID id_axis;
static ID id_strides;
static ID id_pads;
static ID id_dilations;
static ID id_kernel;
static ID id_scale_a;
static ID id_scale_b;
static ID id_zero_point_a;
static ID id_zero_point_b;
static ID id_scale_out;
static ID id_zero_point_out;

// -----------------------------------------------------------------------------
// Utilities
// -----------------------------------------------------------------------------

static void tensor_free(void* ptr) {
  auto* data = reinterpret_cast<TensorData*>(ptr);
  delete data;
}

static size_t tensor_memsize(const void* ptr) {
  return sizeof(TensorData);
}

static const rb_data_type_t tensor_type = {
    "ExecuTorch::Tensor",
    {nullptr, tensor_free, tensor_memsize},
    nullptr,
    nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY,
};

static TensorData* get_tensor(VALUE self) {
  TensorData* data;
  TypedData_Get_Struct(self, TensorData, &tensor_type, data);
  return data;
}

static VALUE dtype_symbol(DType dtype) {
  switch (dtype) {
    case DType::Float32:
      return ID2SYM(rb_intern("float32"));
    case DType::Float64:
      return ID2SYM(rb_intern("float64"));
    case DType::Int32:
      return ID2SYM(rb_intern("int32"));
    case DType::Int64:
      return ID2SYM(rb_intern("int64"));
  }
  return ID2SYM(rb_intern("float32"));
}

static DType dtype_from_value(VALUE value) {
  if (NIL_P(value)) {
    return DType::Float32;
  }
  VALUE sym = rb_to_symbol(value);
  ID id = SYM2ID(sym);
  if (id == rb_intern("float32")) {
    return DType::Float32;
  } else if (id == rb_intern("float64")) {
    return DType::Float64;
  } else if (id == rb_intern("int32")) {
    return DType::Int32;
  } else if (id == rb_intern("int64")) {
    return DType::Int64;
  }
  rb_raise(rb_eArgError, "unsupported dtype");
  return DType::Float32;
}

static double cast_number(VALUE value) {
  if (!RB_TYPE_P(value, T_FIXNUM) && !RB_TYPE_P(value, T_BIGNUM) &&
      !RB_TYPE_P(value, T_FLOAT) && !rb_respond_to(value, rb_intern("to_f"))) {
    rb_raise(rb_eTypeError, "expected numeric value");
  }
  return NUM2DBL(value);
}

static double convert_to_storage(VALUE value, DType dtype) {
  (void)dtype;
  return cast_number(value);
}

static long long convert_to_int(double value) {
  return static_cast<long long>(std::llround(value));
}

static std::vector<size_t> infer_shape(VALUE obj);

static std::vector<size_t> infer_shape(VALUE obj) {
  if (!RB_TYPE_P(obj, T_ARRAY)) {
    return {};
  }
  long len = RARRAY_LEN(obj);
  std::vector<size_t> child_shape;
  if (len > 0) {
    VALUE first = rb_ary_entry(obj, 0);
    child_shape = infer_shape(first);
    for (long i = 1; i < len; ++i) {
      VALUE item = rb_ary_entry(obj, i);
      std::vector<size_t> other = infer_shape(item);
      if (other != child_shape) {
        rb_raise(rb_eRuntimeError, "ragged tensor");
      }
    }
  }
  std::vector<size_t> result;
  result.reserve(child_shape.size() + 1);
  result.push_back(static_cast<size_t>(len));
  result.insert(result.end(), child_shape.begin(), child_shape.end());
  return result;
}

static void flatten(VALUE obj, std::vector<double>& out, DType dtype) {
  if (!RB_TYPE_P(obj, T_ARRAY)) {
    out.push_back(convert_to_storage(obj, dtype));
    return;
  }
  long len = RARRAY_LEN(obj);
  for (long i = 0; i < len; ++i) {
    flatten(rb_ary_entry(obj, i), out, dtype);
  }
}

static VALUE rebuild_array(const TensorData& tensor, size_t dim_index, size_t& cursor) {
  if (dim_index >= tensor.shape.size()) {
    double value = tensor.values[cursor++];
    if (tensor.dtype == DType::Int32 || tensor.dtype == DType::Int64) {
      return LL2NUM(convert_to_int(value));
    }
    return DBL2NUM(value);
  }
  size_t dim = tensor.shape[dim_index];
  VALUE array = rb_ary_new_capa(static_cast<long>(dim));
  for (size_t i = 0; i < dim; ++i) {
    VALUE child = rebuild_array(tensor, dim_index + 1, cursor);
    rb_ary_push(array, child);
  }
  return array;
}

static TensorData build_from_nested(VALUE obj, DType dtype) {
  std::vector<size_t> shape = infer_shape(obj);
  std::vector<double> values;
  values.reserve(shape.empty() ? 1 : std::accumulate(shape.begin(), shape.end(), static_cast<size_t>(1), std::multiplies<size_t>()));
  flatten(obj, values, dtype);
  size_t required = shape.empty() ? 1 : std::accumulate(shape.begin(), shape.end(), static_cast<size_t>(1), std::multiplies<size_t>());
  if (values.size() != required) {
    rb_raise(rb_eRuntimeError, "element count mismatch");
  }
  TensorData tensor;
  tensor.shape = std::move(shape);
  tensor.values = std::move(values);
  tensor.dtype = dtype;
  return tensor;
}

static TensorData build_from_hash(VALUE hash) {
  VALUE dtype_val = rb_hash_aref(hash, ID2SYM(id_dtype));
  if (NIL_P(dtype_val)) {
    dtype_val = rb_hash_aref(hash, rb_str_new_cstr("dtype"));
  }
  DType dtype = dtype_from_value(dtype_val);

  VALUE shape_val = rb_hash_aref(hash, ID2SYM(id_shape));
  if (NIL_P(shape_val)) {
    shape_val = rb_hash_aref(hash, rb_str_new_cstr("shape"));
  }
  if (NIL_P(shape_val) || !RB_TYPE_P(shape_val, T_ARRAY)) {
    rb_raise(rb_eArgError, "tensor hash missing shape");
  }
  std::vector<size_t> shape;
  long shape_len = RARRAY_LEN(shape_val);
  shape.reserve(shape_len);
  for (long i = 0; i < shape_len; ++i) {
    shape.push_back(static_cast<size_t>(NUM2LONG(rb_ary_entry(shape_val, i))));
  }

  VALUE data_val = rb_hash_aref(hash, ID2SYM(id_data));
  if (NIL_P(data_val)) {
    data_val = rb_hash_aref(hash, rb_str_new_cstr("data"));
  }
  if (NIL_P(data_val) || !RB_TYPE_P(data_val, T_ARRAY)) {
    rb_raise(rb_eArgError, "tensor hash missing data");
  }
  std::vector<double> values;
  values.reserve(RARRAY_LEN(data_val));
  long len = RARRAY_LEN(data_val);
  for (long i = 0; i < len; ++i) {
    values.push_back(convert_to_storage(rb_ary_entry(data_val, i), dtype));
  }
  TensorData tensor;
  tensor.shape = std::move(shape);
  tensor.values = std::move(values);
  tensor.dtype = dtype;
  if (tensor.size() != tensor.values.size()) {
    rb_raise(rb_eRuntimeError, "element count mismatch");
  }
  return tensor;
}

static VALUE tensor_build(VALUE klass, TensorData&& tensor) {
  TensorData* storage = new TensorData(std::move(tensor));
  return TypedData_Wrap_Struct(klass, &tensor_type, storage);
}

static VALUE tensor_allocate(VALUE klass) {
  TensorData* data = new TensorData();
  return TypedData_Wrap_Struct(klass, &tensor_type, data);
}

static TensorData clone_tensor(const TensorData& tensor) {
  TensorData copy;
  copy.shape = tensor.shape;
  copy.values = tensor.values;
  copy.dtype = tensor.dtype;
  return copy;
}

static size_t axis_index(long axis, size_t rank) {
  long normalized = axis < 0 ? static_cast<long>(rank) + axis : axis;
  if (normalized < 0 || normalized >= static_cast<long>(rank)) {
    rb_raise(rb_eArgError, "axis %ld is invalid", axis);
  }
  return static_cast<size_t>(normalized);
}

static TensorData elementwise(const TensorData& lhs, const TensorData& rhs,
                              double (*op)(double, double), DType dtype) {
  if (lhs.shape != rhs.shape) {
    rb_raise(rb_eRuntimeError, "shape mismatch for elementwise op");
  }
  TensorData result;
  result.shape = lhs.shape;
  result.values.resize(lhs.values.size());
  result.dtype = dtype;
  for (size_t i = 0; i < lhs.values.size(); ++i) {
    result.values[i] = op(lhs.values[i], rhs.values[i]);
  }
  return result;
}

static TensorData map_values(const TensorData& tensor, double (*op)(double)) {
  TensorData result = clone_tensor(tensor);
  for (double& value : result.values) {
    value = op(value);
  }
  if (tensor.dtype == DType::Int32 || tensor.dtype == DType::Int64) {
    result.dtype = DType::Float32;
  }
  return result;
}

static double op_add(double a, double b) { return a + b; }
static double op_sub(double a, double b) { return a - b; }
static double op_mul(double a, double b) { return a * b; }
static double op_div(double a, double b) { return a / b; }

static DType promote_dtype(DType lhs, DType rhs) {
  if (lhs == DType::Float64 || rhs == DType::Float64) {
    return DType::Float64;
  }
  if (lhs == DType::Float32 || rhs == DType::Float32) {
    return DType::Float32;
  }
  if (lhs == DType::Int64 || rhs == DType::Int64) {
    return DType::Int64;
  }
  return DType::Int32;
}

static TensorData tensor_from_numeric(VALUE value, DType dtype) {
  TensorData tensor;
  tensor.shape = {};
  tensor.dtype = dtype;
  tensor.values.push_back(convert_to_storage(value, dtype));
  return tensor;
}

static TensorData tensor_from_value(VALUE value, DType dtype) {
  if (rb_typeddata_is_kind_of(value, &tensor_type)) {
    return clone_tensor(*get_tensor(value));
  }
  if (RB_TYPE_P(value, T_HASH)) {
    return build_from_hash(value);
  }
  if (RB_TYPE_P(value, T_ARRAY)) {
    return build_from_nested(value, dtype);
  }
  if (rb_obj_is_kind_of(value, rb_cNumeric)) {
    return tensor_from_numeric(value, dtype);
  }
  rb_raise(rb_eTypeError, "cannot convert value to tensor");
  return TensorData();
}

struct Pair2D {
  long first;
  long second;
};

static Pair2D parse_pair(VALUE value, long default_first, long default_second, const char* name) {
  if (NIL_P(value)) {
    return {default_first, default_second};
  }
  if (!RB_TYPE_P(value, T_ARRAY) || RARRAY_LEN(value) < 2) {
    rb_raise(rb_eArgError, "%s must be an array of two integers", name);
  }
  VALUE first = rb_ary_entry(value, 0);
  VALUE second = rb_ary_entry(value, 1);
  return {NUM2LONG(first), NUM2LONG(second)};
}

static VALUE tensor_shape(VALUE self) {
  TensorData* tensor = get_tensor(self);
  VALUE array = rb_ary_new_capa(tensor->shape.size());
  for (size_t dim : tensor->shape) {
    rb_ary_push(array, SIZET2NUM(dim));
  }
  return array;
}

static VALUE tensor_dtype(VALUE self) {
  return dtype_symbol(get_tensor(self)->dtype);
}

static VALUE tensor_size(VALUE self) {
  return SIZET2NUM(get_tensor(self)->size());
}

static VALUE tensor_rank(VALUE self) {
  TensorData* tensor = get_tensor(self);
  return SIZET2NUM(tensor->shape.size());
}

static VALUE tensor_scalar(VALUE self) {
  TensorData* tensor = get_tensor(self);
  return tensor->shape.empty() ? Qtrue : Qfalse;
}

static VALUE tensor_data(VALUE self) {
  TensorData* tensor = get_tensor(self);
  VALUE array = rb_ary_new_capa(tensor->values.size());
  for (double value : tensor->values) {
    if (tensor->dtype == DType::Int32 || tensor->dtype == DType::Int64) {
      rb_ary_push(array, LL2NUM(convert_to_int(value)));
    } else {
      rb_ary_push(array, DBL2NUM(value));
    }
  }
  return array;
}

static VALUE tensor_to_a(VALUE self) {
  TensorData* tensor = get_tensor(self);
  size_t cursor = 0;
  return rebuild_array(*tensor, 0, cursor);
}

static VALUE tensor_reshape(VALUE self, VALUE new_shape_val) {
  TensorData* tensor = get_tensor(self);
  if (!RB_TYPE_P(new_shape_val, T_ARRAY)) {
    rb_raise(rb_eTypeError, "reshape expects array shape");
  }
  std::vector<size_t> new_shape;
  long len = RARRAY_LEN(new_shape_val);
  new_shape.reserve(len);
  for (long i = 0; i < len; ++i) {
    new_shape.push_back(static_cast<size_t>(NUM2LONG(rb_ary_entry(new_shape_val, i))));
  }
  size_t required = new_shape.empty() ? 1 : std::accumulate(new_shape.begin(), new_shape.end(), static_cast<size_t>(1), std::multiplies<size_t>());
  if (required != tensor->size()) {
    rb_raise(rb_eRuntimeError, "reshape size mismatch");
  }
  TensorData reshaped = clone_tensor(*tensor);
  reshaped.shape = std::move(new_shape);
  return tensor_build(CLASS_OF(self), std::move(reshaped));
}

static VALUE tensor_unary_op(VALUE self, double (*op)(double)) {
  TensorData mapped = map_values(*get_tensor(self), op);
  return tensor_build(CLASS_OF(self), std::move(mapped));
}

static VALUE tensor_elementwise_op(VALUE self, VALUE other, double (*op)(double, double)) {
  TensorData lhs = clone_tensor(*get_tensor(self));
  TensorData rhs;
  if (rb_typeddata_is_kind_of(other, &tensor_type)) {
    rhs = clone_tensor(*get_tensor(other));
  } else if (rb_obj_is_kind_of(other, rb_cNumeric)) {
    rhs = clone_tensor(*get_tensor(self));
    double scalar = NUM2DBL(other);
    std::fill(rhs.values.begin(), rhs.values.end(), scalar);
  } else {
    rb_raise(rb_eTypeError, "unsupported operand type");
  }
  DType dtype = promote_dtype(lhs.dtype, rhs.dtype);
  TensorData result = elementwise(lhs, rhs, op, dtype);
  result.dtype = dtype;
  return tensor_build(CLASS_OF(self), std::move(result));
}

static VALUE tensor_add(VALUE self, VALUE other) {
  return tensor_elementwise_op(self, other, op_add);
}

static VALUE tensor_sub(VALUE self, VALUE other) {
  return tensor_elementwise_op(self, other, op_sub);
}

static VALUE tensor_mul(VALUE self, VALUE other) {
  return tensor_elementwise_op(self, other, op_mul);
}

static VALUE tensor_div(VALUE self, VALUE other) {
  return tensor_elementwise_op(self, other, op_div);
}

static VALUE tensor_relu(VALUE self) {
  auto relu_fn = [](double v) { return v > 0.0 ? v : 0.0; };
  TensorData result = clone_tensor(*get_tensor(self));
  for (double& value : result.values) {
    value = relu_fn(value);
  }
  result.dtype = DType::Float32;
  return tensor_build(CLASS_OF(self), std::move(result));
}

static VALUE tensor_sigmoid(VALUE self) {
  auto fn = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
  return tensor_unary_op(self, fn);
}

static VALUE tensor_tanh(VALUE self) {
  auto fn = [](double v) { return std::tanh(v); };
  return tensor_unary_op(self, fn);
}

static VALUE tensor_softmax(int argc, VALUE* argv, VALUE self) {
  VALUE kwargs;
  rb_scan_args(argc, argv, "0:", &kwargs);
  VALUE axis_val = Qnil;
  if (!NIL_P(kwargs)) {
    axis_val = rb_hash_aref(kwargs, ID2SYM(id_axis));
  }
  long axis = NIL_P(axis_val) ? -1 : NUM2LONG(axis_val);

  TensorData* tensor = get_tensor(self);
  size_t rank = tensor->shape.size();
  size_t ax = axis_index(axis, rank);
  size_t stride = tensor->shape[ax];
  size_t inner = 1;
  for (size_t i = ax + 1; i < rank; ++i) {
    inner *= tensor->shape[i];
  }
  size_t outer = tensor->size() / (stride * inner);

  TensorData result = clone_tensor(*tensor);
  result.dtype = DType::Float32;
  size_t block = stride * inner;
  for (size_t o = 0; o < outer; ++o) {
    for (size_t in = 0; in < inner; ++in) {
      size_t offset = o * block + in;
      double max_val = -std::numeric_limits<double>::infinity();
      for (size_t s = 0; s < stride; ++s) {
        max_val = std::max(max_val, tensor->values[offset + s * inner]);
      }
      double sum = 0.0;
      for (size_t s = 0; s < stride; ++s) {
        double val = std::exp(tensor->values[offset + s * inner] - max_val);
        result.values[offset + s * inner] = val;
        sum += val;
      }
      for (size_t s = 0; s < stride; ++s) {
        result.values[offset + s * inner] /= sum;
      }
    }
  }
  return tensor_build(CLASS_OF(self), std::move(result));
}

static VALUE tensor_matmul(VALUE self, VALUE other) {
  TensorData* lhs = get_tensor(self);
  TensorData rhs_data = tensor_from_value(other, lhs->dtype);
  if (lhs->shape.size() != 2 || rhs_data.shape.size() != 2) {
    rb_raise(rb_eRuntimeError, "matmul expects 2D tensors");
  }
  size_t m = lhs->shape[0];
  size_t k = lhs->shape[1];
  size_t k_rhs = rhs_data.shape[0];
  size_t n = rhs_data.shape[1];
  if (k != k_rhs) {
    rb_raise(rb_eRuntimeError, "matmul dimension mismatch");
  }
  TensorData result;
  result.shape = {m, n};
  result.dtype = promote_dtype(lhs->dtype, rhs_data.dtype);
  result.values.assign(m * n, 0.0);
  for (size_t i = 0; i < m; ++i) {
    for (size_t p = 0; p < k; ++p) {
      double left = lhs->values[i * k + p];
      if (left == 0.0) continue;
      for (size_t j = 0; j < n; ++j) {
        result.values[i * n + j] += left * rhs_data.values[p * n + j];
      }
    }
  }
  return tensor_build(CLASS_OF(self), std::move(result));
}

static VALUE tensor_transpose(VALUE self) {
  TensorData* tensor = get_tensor(self);
  if (tensor->shape.size() != 2) {
    rb_raise(rb_eRuntimeError, "transpose only defined for 2D tensors");
  }
  size_t rows = tensor->shape[0];
  size_t cols = tensor->shape[1];
  TensorData result;
  result.shape = {cols, rows};
  result.dtype = tensor->dtype;
  result.values.assign(rows * cols, 0.0);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      result.values[j * rows + i] = tensor->values[i * cols + j];
    }
  }
  return tensor_build(CLASS_OF(self), std::move(result));
}

static VALUE tensor_conv2d(int argc, VALUE* argv, VALUE self) {
  VALUE weight_val;
  VALUE bias_val = Qnil;
  VALUE kwargs = Qnil;
  rb_scan_args(argc, argv, "11:", &weight_val, &bias_val, &kwargs);

  TensorData input = clone_tensor(*get_tensor(self));
  TensorData weight = tensor_from_value(weight_val, input.dtype);
  if (input.shape.size() != 4 || weight.shape.size() != 4) {
    rb_raise(rb_eRuntimeError, "conv2d expects 4D input and weight tensors");
  }
  size_t batch = input.shape[0];
  size_t in_channels = input.shape[1];
  size_t in_h = input.shape[2];
  size_t in_w = input.shape[3];
  size_t out_channels = weight.shape[0];
  size_t weight_in = weight.shape[1];
  size_t kernel_h = weight.shape[2];
  size_t kernel_w = weight.shape[3];
  if (weight_in != in_channels) {
    rb_raise(rb_eRuntimeError, "conv2d weight in_channels mismatch");
  }

  VALUE strides_val = NIL_P(kwargs) ? Qnil : rb_hash_aref(kwargs, ID2SYM(id_strides));
  VALUE pads_val = NIL_P(kwargs) ? Qnil : rb_hash_aref(kwargs, ID2SYM(id_pads));
  VALUE dilations_val = NIL_P(kwargs) ? Qnil : rb_hash_aref(kwargs, ID2SYM(id_dilations));
  Pair2D strides = parse_pair(strides_val, 1, 1, "strides");
  Pair2D pads = parse_pair(pads_val, 0, 0, "pads");
  Pair2D dilations = parse_pair(dilations_val, 1, 1, "dilations");

  long out_h_long =
      (static_cast<long>(in_h) + 2 * pads.first - dilations.first * (static_cast<long>(kernel_h) - 1) - 1) /
          strides.first +
      1;
  long out_w_long =
      (static_cast<long>(in_w) + 2 * pads.second - dilations.second * (static_cast<long>(kernel_w) - 1) - 1) /
          strides.second +
      1;
  if (out_h_long <= 0 || out_w_long <= 0) {
    rb_raise(rb_eRuntimeError, "invalid conv2d configuration produced non-positive output size");
  }
  size_t out_h = static_cast<size_t>(out_h_long);
  size_t out_w = static_cast<size_t>(out_w_long);

  TensorData bias;
  bool has_bias = !NIL_P(bias_val);
  if (has_bias) {
    bias = tensor_from_value(bias_val, weight.dtype);
    if (bias.shape.size() != 1 || bias.shape[0] != out_channels) {
      rb_raise(rb_eRuntimeError, "conv2d bias must be 1D with size equal to out_channels");
    }
  }

  TensorData result;
  result.shape = {batch, out_channels, out_h, out_w};
  result.dtype = promote_dtype(input.dtype, weight.dtype);
  result.values.assign(batch * out_channels * out_h * out_w, 0.0);

  size_t input_c_stride = in_h * in_w;
  size_t input_n_stride = in_channels * input_c_stride;
  size_t weight_c_stride = kernel_h * kernel_w;
  size_t weight_o_stride = in_channels * weight_c_stride;
  size_t output_c_stride = out_h * out_w;
  size_t output_n_stride = out_channels * output_c_stride;

  for (size_t n = 0; n < batch; ++n) {
    for (size_t oc = 0; oc < out_channels; ++oc) {
      for (size_t oh = 0; oh < out_h; ++oh) {
        for (size_t ow = 0; ow < out_w; ++ow) {
          double acc = has_bias ? bias.values[oc] : 0.0;
          for (size_t ic = 0; ic < in_channels; ++ic) {
            for (size_t kh = 0; kh < kernel_h; ++kh) {
              long in_y = static_cast<long>(oh) * strides.first - pads.first + static_cast<long>(kh) * dilations.first;
              if (in_y < 0 || in_y >= static_cast<long>(in_h)) {
                continue;
              }
              for (size_t kw = 0; kw < kernel_w; ++kw) {
                long in_x =
                    static_cast<long>(ow) * strides.second - pads.second + static_cast<long>(kw) * dilations.second;
                if (in_x < 0 || in_x >= static_cast<long>(in_w)) {
                  continue;
                }
                size_t input_index =
                    n * input_n_stride + ic * input_c_stride + static_cast<size_t>(in_y) * in_w + static_cast<size_t>(in_x);
                size_t weight_index =
                    oc * weight_o_stride + ic * weight_c_stride + kh * kernel_w + kw;
                acc += input.values[input_index] * weight.values[weight_index];
              }
            }
          }
          size_t output_index = n * output_n_stride + oc * output_c_stride + oh * out_w + ow;
          result.values[output_index] = acc;
        }
      }
    }
  }
  return tensor_build(CLASS_OF(self), std::move(result));
}

static VALUE tensor_maxpool2d(int argc, VALUE* argv, VALUE self) {
  VALUE kwargs = Qnil;
  rb_scan_args(argc, argv, "0:", &kwargs);
  if (NIL_P(kwargs)) {
    rb_raise(rb_eArgError, "maxpool2d expects keyword arguments");
  }
  VALUE kernel_val = rb_hash_aref(kwargs, ID2SYM(id_kernel));
  if (NIL_P(kernel_val)) {
    rb_raise(rb_eArgError, "maxpool2d requires :kernel option");
  }
  Pair2D kernel = parse_pair(kernel_val, 1, 1, "kernel");
  VALUE stride_val = rb_hash_aref(kwargs, ID2SYM(id_strides));
  Pair2D strides = parse_pair(stride_val, kernel.first, kernel.second, "strides");
  VALUE pads_val = rb_hash_aref(kwargs, ID2SYM(id_pads));
  Pair2D pads = parse_pair(pads_val, 0, 0, "pads");

  TensorData* tensor = get_tensor(self);
  if (tensor->shape.size() != 4) {
    rb_raise(rb_eRuntimeError, "maxpool2d expects a 4D input tensor");
  }
  size_t batch = tensor->shape[0];
  size_t channels = tensor->shape[1];
  size_t in_h = tensor->shape[2];
  size_t in_w = tensor->shape[3];

  long out_h_long =
      (static_cast<long>(in_h) + 2 * pads.first - static_cast<long>(kernel.first)) / strides.first + 1;
  long out_w_long =
      (static_cast<long>(in_w) + 2 * pads.second - static_cast<long>(kernel.second)) / strides.second + 1;
  if (out_h_long <= 0 || out_w_long <= 0) {
    rb_raise(rb_eRuntimeError, "invalid maxpool2d configuration produced non-positive output size");
  }
  size_t out_h = static_cast<size_t>(out_h_long);
  size_t out_w = static_cast<size_t>(out_w_long);

  TensorData result = clone_tensor(*tensor);
  result.shape = {batch, channels, out_h, out_w};
  result.values.assign(batch * channels * out_h * out_w, 0.0);

  size_t input_c_stride = in_h * in_w;
  size_t input_n_stride = channels * input_c_stride;
  size_t output_c_stride = out_h * out_w;
  size_t output_n_stride = channels * output_c_stride;

  for (size_t n = 0; n < batch; ++n) {
    for (size_t c = 0; c < channels; ++c) {
      for (size_t oh = 0; oh < out_h; ++oh) {
        for (size_t ow = 0; ow < out_w; ++ow) {
          double current_max = -std::numeric_limits<double>::infinity();
          for (size_t kh = 0; kh < static_cast<size_t>(kernel.first); ++kh) {
            long in_y = static_cast<long>(oh) * strides.first - pads.first + static_cast<long>(kh);
            if (in_y < 0 || in_y >= static_cast<long>(in_h)) {
              continue;
            }
            for (size_t kw = 0; kw < static_cast<size_t>(kernel.second); ++kw) {
              long in_x = static_cast<long>(ow) * strides.second - pads.second + static_cast<long>(kw);
              if (in_x < 0 || in_x >= static_cast<long>(in_w)) {
                continue;
              }
              size_t input_index =
                  n * input_n_stride + c * input_c_stride + static_cast<size_t>(in_y) * in_w + static_cast<size_t>(in_x);
              current_max = std::max(current_max, tensor->values[input_index]);
            }
          }
          size_t output_index = n * output_n_stride + c * output_c_stride + oh * out_w + ow;
          result.values[output_index] = current_max;
        }
      }
    }
  }
  return tensor_build(CLASS_OF(self), std::move(result));
}

static VALUE tensor_quantized_add(int argc, VALUE* argv, VALUE klass) {
  VALUE a_val;
  VALUE b_val;
  VALUE kwargs = Qnil;
  rb_scan_args(argc, argv, "20:", &a_val, &b_val, &kwargs);
  if (NIL_P(kwargs)) {
    rb_raise(rb_eArgError, "quantized_add requires keyword arguments");
  }
  VALUE scale_a_val = rb_hash_aref(kwargs, ID2SYM(id_scale_a));
  VALUE scale_b_val = rb_hash_aref(kwargs, ID2SYM(id_scale_b));
  VALUE scale_out_val = rb_hash_aref(kwargs, ID2SYM(id_scale_out));
  VALUE zp_a_val = rb_hash_aref(kwargs, ID2SYM(id_zero_point_a));
  VALUE zp_b_val = rb_hash_aref(kwargs, ID2SYM(id_zero_point_b));
  VALUE zp_out_val = rb_hash_aref(kwargs, ID2SYM(id_zero_point_out));
  if (NIL_P(scale_a_val) || NIL_P(scale_b_val) || NIL_P(scale_out_val) || NIL_P(zp_a_val) ||
      NIL_P(zp_b_val) || NIL_P(zp_out_val)) {
    rb_raise(rb_eArgError, "quantized_add requires scale_* and zero_point_* keyword arguments");
  }

  TensorData a = tensor_from_value(a_val, DType::Int32);
  TensorData b = tensor_from_value(b_val, DType::Int32);
  if (a.shape != b.shape) {
    rb_raise(rb_eRuntimeError, "quantized_add tensors must have the same shape");
  }

  double scale_a = NUM2DBL(scale_a_val);
  double scale_b = NUM2DBL(scale_b_val);
  double scale_out = NUM2DBL(scale_out_val);
  double zero_point_a = NUM2DBL(zp_a_val);
  double zero_point_b = NUM2DBL(zp_b_val);
  double zero_point_out = NUM2DBL(zp_out_val);

  TensorData result;
  result.shape = a.shape;
  result.dtype = DType::Int32;
  result.values.resize(a.values.size());

  for (size_t i = 0; i < a.values.size(); ++i) {
    double real_a = (a.values[i] - zero_point_a) * scale_a;
    double real_b = (b.values[i] - zero_point_b) * scale_b;
    double sum = (real_a + real_b) / scale_out + zero_point_out;
    long long rounded = llround(sum);
    if (rounded > std::numeric_limits<int32_t>::max()) {
      rounded = std::numeric_limits<int32_t>::max();
    } else if (rounded < std::numeric_limits<int32_t>::min()) {
      rounded = std::numeric_limits<int32_t>::min();
    }
    result.values[i] = static_cast<double>(rounded);
  }

  return tensor_build(klass, std::move(result));
}

static VALUE tensor_eq(VALUE self, VALUE other) {
  if (!rb_typeddata_is_kind_of(other, &tensor_type)) {
    return Qfalse;
  }
  TensorData* lhs = get_tensor(self);
  TensorData* rhs = get_tensor(other);
  if (lhs->dtype != rhs->dtype || lhs->shape != rhs->shape) {
    return Qfalse;
  }
  return lhs->values == rhs->values ? Qtrue : Qfalse;
}

static VALUE tensor_hash(VALUE self) {
  TensorData* tensor = get_tensor(self);
  VALUE h = SIZET2NUM(tensor->shape.size());
  for (double value : tensor->values) {
    h = rb_funcall(h, rb_intern("*"), 1, INT2NUM(31));
    h = rb_funcall(h, rb_intern("+"), 1, DBL2NUM(value));
  }
  return h;
}

static VALUE tensor_coerce(VALUE self, VALUE other) {
  if (rb_obj_is_kind_of(other, rb_cNumeric)) {
    TensorData* tensor = get_tensor(self);
    TensorData coerced;
    coerced.shape = tensor->shape;
    coerced.dtype = tensor->dtype;
    coerced.values.assign(tensor->values.size(), NUM2DBL(other));
    VALUE wrapped = tensor_build(CLASS_OF(self), std::move(coerced));
    VALUE ary = rb_ary_new();
    rb_ary_push(ary, wrapped);
    rb_ary_push(ary, self);
    return ary;
  }
  rb_raise(rb_eTypeError, "cannot coerce value");
  return Qnil;
}

static VALUE tensor_inspect(VALUE self) {
  TensorData* tensor = get_tensor(self);
  VALUE shape_str = rb_funcall(tensor_shape(self), rb_intern("inspect"), 0);
  VALUE dtype_str = rb_id2str(SYM2ID(dtype_symbol(tensor->dtype)));
  VALUE format = rb_sprintf("#<ExecuTorch::Tensor shape=%s dtype=%s>",
                            StringValueCStr(shape_str),
                            StringValueCStr(dtype_str));
  return format;
}

static VALUE tensor_initialize(int argc, VALUE* argv, VALUE self) {
  rb_raise(rb_eRuntimeError, "use factory methods to create tensors");
  return self;
}

static VALUE tensor_from_nested_array(int argc, VALUE* argv, VALUE klass) {
  VALUE obj;
  VALUE kwargs;
  rb_scan_args(argc, argv, "1:", &obj, &kwargs);
  VALUE dtype_val = Qnil;
  if (!NIL_P(kwargs)) {
    dtype_val = rb_hash_aref(kwargs, ID2SYM(id_dtype));
  }
  DType dtype = dtype_from_value(dtype_val);
  TensorData tensor = build_from_nested(obj, dtype);
  return tensor_build(klass, std::move(tensor));
}

static VALUE tensor_from_hash(int argc, VALUE* argv, VALUE klass) {
  VALUE hash;
  rb_scan_args(argc, argv, "1", &hash);
  if (!RB_TYPE_P(hash, T_HASH)) {
    rb_raise(rb_eTypeError, "expected hash");
  }
  TensorData tensor = build_from_hash(hash);
  return tensor_build(klass, std::move(tensor));
}

static VALUE tensor_wrap_method(int argc, VALUE* argv, VALUE klass) {
  VALUE value;
  VALUE kwargs;
  rb_scan_args(argc, argv, "1:", &value, &kwargs);
  if (rb_typeddata_is_kind_of(value, &tensor_type)) {
    return value;
  }
  VALUE dtype_val = Qnil;
  if (!NIL_P(kwargs)) {
    dtype_val = rb_hash_aref(kwargs, ID2SYM(id_dtype));
  }
  DType dtype = dtype_from_value(dtype_val);
  TensorData tensor = tensor_from_value(value, dtype);
  return tensor_build(klass, std::move(tensor));
}

static VALUE tensor_supported_dtypes(VALUE klass) {
  VALUE array = rb_ary_new();
  rb_ary_push(array, ID2SYM(rb_intern("float32")));
  rb_ary_push(array, ID2SYM(rb_intern("float64")));
  rb_ary_push(array, ID2SYM(rb_intern("int32")));
  rb_ary_push(array, ID2SYM(rb_intern("int64")));
  return array;
}

}  // namespace

extern "C" void Init_executorch_native(void) {
  id_dtype = rb_intern("dtype");
  id_shape = rb_intern("shape");
  id_data = rb_intern("data");
  id_axis = rb_intern("axis");
  id_strides = rb_intern("strides");
  id_pads = rb_intern("pads");
  id_dilations = rb_intern("dilations");
  id_kernel = rb_intern("kernel");
  id_scale_a = rb_intern("scale_a");
  id_scale_b = rb_intern("scale_b");
  id_zero_point_a = rb_intern("zero_point_a");
  id_zero_point_b = rb_intern("zero_point_b");
  id_scale_out = rb_intern("scale_out");
  id_zero_point_out = rb_intern("zero_point_out");

  mExecuTorch = rb_define_module("ExecuTorch");
  cTensor = rb_define_class_under(mExecuTorch, "Tensor", rb_cObject);
  rb_define_alloc_func(cTensor, tensor_allocate);
  rb_define_method(cTensor, "initialize", RUBY_METHOD_FUNC(tensor_initialize), -1);

  rb_define_singleton_method(cTensor, "from_nested_array", RUBY_METHOD_FUNC(tensor_from_nested_array), -1);
  rb_define_singleton_method(cTensor, "from_hash", RUBY_METHOD_FUNC(tensor_from_hash), -2);
  rb_define_singleton_method(cTensor, "wrap", RUBY_METHOD_FUNC(tensor_wrap_method), -1);
  rb_define_singleton_method(cTensor, "supported_dtypes", RUBY_METHOD_FUNC(tensor_supported_dtypes), 0);

  rb_define_method(cTensor, "shape", RUBY_METHOD_FUNC(tensor_shape), 0);
  rb_define_method(cTensor, "dtype", RUBY_METHOD_FUNC(tensor_dtype), 0);
  rb_define_method(cTensor, "data", RUBY_METHOD_FUNC(tensor_data), 0);
  rb_define_method(cTensor, "size", RUBY_METHOD_FUNC(tensor_size), 0);
  rb_define_method(cTensor, "rank", RUBY_METHOD_FUNC(tensor_rank), 0);
  rb_define_method(cTensor, "scalar?", RUBY_METHOD_FUNC(tensor_scalar), 0);
  rb_define_method(cTensor, "to_a", RUBY_METHOD_FUNC(tensor_to_a), 0);
  rb_define_method(cTensor, "reshape", RUBY_METHOD_FUNC(tensor_reshape), 1);

  rb_define_method(cTensor, "+", RUBY_METHOD_FUNC(tensor_add), 1);
  rb_define_method(cTensor, "-", RUBY_METHOD_FUNC(tensor_sub), 1);
  rb_define_method(cTensor, "*", RUBY_METHOD_FUNC(tensor_mul), 1);
  rb_define_method(cTensor, "/", RUBY_METHOD_FUNC(tensor_div), 1);

  rb_define_method(cTensor, "relu", RUBY_METHOD_FUNC(tensor_relu), 0);
  rb_define_method(cTensor, "sigmoid", RUBY_METHOD_FUNC(tensor_sigmoid), 0);
  rb_define_method(cTensor, "tanh", RUBY_METHOD_FUNC(tensor_tanh), 0);
  rb_define_method(cTensor, "softmax", RUBY_METHOD_FUNC(tensor_softmax), -1);
  rb_define_method(cTensor, "matmul", RUBY_METHOD_FUNC(tensor_matmul), 1);
  rb_define_method(cTensor, "transpose", RUBY_METHOD_FUNC(tensor_transpose), 0);
  rb_define_method(cTensor, "conv2d", RUBY_METHOD_FUNC(tensor_conv2d), -1);
  rb_define_method(cTensor, "maxpool2d", RUBY_METHOD_FUNC(tensor_maxpool2d), -1);

  rb_define_method(cTensor, "==", RUBY_METHOD_FUNC(tensor_eq), 1);
  rb_define_method(cTensor, "hash", RUBY_METHOD_FUNC(tensor_hash), 0);
  rb_define_method(cTensor, "coerce", RUBY_METHOD_FUNC(tensor_coerce), 1);
  rb_define_method(cTensor, "inspect", RUBY_METHOD_FUNC(tensor_inspect), 0);

  rb_define_singleton_method(cTensor, "quantized_add", RUBY_METHOD_FUNC(tensor_quantized_add), -1);
}
