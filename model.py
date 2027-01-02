"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    if(len(shape)==0):return 1
    ans = shape[0]
    for i in range (1, len(shape)):
        ans *= shape[i]
    return ans

# Step 2 - argsort
import numpy as np
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    return np.array(values).argsort().tolist()

# Step 3 - make_op_enums
from enum import Enum

def make_op_enums():
    UnaryOps = Enum("UnaryOps", ["NEG", "RELU", "LOG", "EXP", "SQRT", "SIGMOID"])
    BinaryOps = Enum("BinaryOps", ["ADD", "SUB", "MUL", "DIV", "CMPLT", "MAX"])
    ReduceOps = Enum("ReduceOps", ["SUM", "MAX"])
    MovementOps = Enum("MovementOps", ["RESHAPE", "EXPAND", "PERMUTE"])
    return UnaryOps, BinaryOps, ReduceOps, MovementOps

# Step 4 - LazyBuffer
class LazyBuffer:
    def __init__(self, np_array):
        # TODO: wrap np_array as an ndarray and expose shape and dtype
        self.shape = np.array(np_array).shape
        self.dtype = np.array(np_array).dtype
        self._np = np.array(np_array)

# Step 5 - lazybuffer_const
import numpy as np
def const(value, shape):

    ans = np.full(shape, value, dtype = np.float32)
    ans = LazyBuffer(ans)
    return ans
LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    
    # TODO: return a LazyBuffer of uniform random floats in [0, 1) with given shape
    if seed == None:
        seed = 67
    rng = np.random.default_rng(seed)    
    return LazyBuffer(rng.random(shape, dtype = np.float32))

# Step 7 - lazybuffer_unary_e
import numpy as np
def e(self, op):
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    ans = self._np
    ans = LazyBuffer(ans)
    if op.name == "NEG":
        ans._np = ans._np * -1
    elif op.name == "RELU":
        ans._np = np.maximum(0, ans._np)
    elif op.name == "LOG":
        ans._np = np.log(ans._np)
    elif op.name == "EXP":
        ans._np = np.exp(ans._np)
    elif op.name == "SQRT":
        ans._np = np.sqrt(ans._np)
    elif op.name == "SIGMOID":
        ans._np = 1/(1+np.exp(ans._np * -1))
    return ans

LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    if op.name == "ADD":
        val = self._np + other._np
    elif op.name == "SUB":
        val = self._np - other._np
    elif op.name == "MUL":
        val = self._np * other._np
    elif op.name == "DIV":
        val = self._np/other._np
    elif op.name == "CMPLT":
        val = (self._np < other._np).astype(np.float32)
    elif op.name == "MAX":
        val = (self._np >= other._np).astype(int) * self._np + (self._np < other._np).astype(int) * other._np
    ans = LazyBuffer(val)
    return ans
    
    
    pass

# Step 9 - lazybuffer_r
def r(self, op, axis):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
  
    if op.name == "MAX":
        if(axis == 0):
            ans = np.max(self._np, axis = 0).reshape(1, -1)
        elif(axis == 1):
            ans = np.max(self._np, axis = 1).reshape(-1, 1)
        else:
            ans = np.max(self._np).reshape(1,1)
    elif op.name == "SUM":
        if(axis == 0):
            ans = np.sum(self._np, axis = 0).reshape(1, -1)
        elif(axis == 1):
            ans = np.sum(self._np, axis = 1).reshape(-1, 1)
        else:
            ans = np.sum(self._np).reshape(1,1)
    return LazyBuffer(ans)

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    # TODO: return a new LazyBuffer with the array reshaped to new_shape
    return LazyBuffer(self._np.reshape(new_shape))
    pass

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    # TODO: broadcast this buffer's size-1 dims out to new_shape
    return LazyBuffer(np.broadcast_to(self._np, new_shape))
    

    pass

# Step 12 - lazybuffer_permute
def permute(self, order):
    # TODO: return a new LazyBuffer with axes reordered according to order
    return LazyBuffer(np.transpose(self._np, order))

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        # TODO: record needs_input_grad, requires_grad, and parents for backprop
        self.needs_input_grad = [t.requires_grad for t in tensors]
        needs_input_grad = []
        require_grad = False
        for t in tensors:
            if(t.requires_grad==None):
                require_grad = None 
                break
            if(t.requires_grad == True):
                require_grad = True 
            
                

        self.requires_grad = require_grad
        if require_grad:
            self.parents = tensors

# Step 14 - function_forward_backward_stubs (not yet solved)
# TODO: implement

# Step 15 - apply (not yet solved)
# TODO: implement

# Step 16 - Neg (not yet solved)
# TODO: implement

# Step 17 - Relu (not yet solved)
# TODO: implement

# Step 18 - Log (not yet solved)
# TODO: implement

# Step 19 - Exp (not yet solved)
# TODO: implement

# Step 20 - Sqrt (not yet solved)
# TODO: implement

# Step 21 - Sigmoid (not yet solved)
# TODO: implement

# Step 22 - Add (not yet solved)
# TODO: implement

# Step 23 - Sub (not yet solved)
# TODO: implement

# Step 24 - Mul (not yet solved)
# TODO: implement

# Step 25 - Div (not yet solved)
# TODO: implement

# Step 26 - sum_function_forward (not yet solved)
# TODO: implement

# Step 27 - sum_function_backward (not yet solved)
# TODO: implement

# Step 28 - max_function_forward (not yet solved)
# TODO: implement

# Step 29 - max_function_backward (not yet solved)
# TODO: implement

# Step 30 - Reshape (not yet solved)
# TODO: implement

# Step 31 - expand_function_forward (not yet solved)
# TODO: implement

# Step 32 - expand_function_backward (not yet solved)
# TODO: implement

# Step 33 - permute_function_forward_backward (not yet solved)
# TODO: implement

# Step 34 - Tensor (not yet solved)
# TODO: implement

# Step 35 - tensor_from_data (not yet solved)
# TODO: implement

# Step 36 - tensor_creation_helpers (not yet solved)
# TODO: implement

# Step 37 - tensor_randn (not yet solved)
# TODO: implement

# Step 38 - build_topological_order (not yet solved)
# TODO: implement

# Step 39 - tensor_backward (not yet solved)
# TODO: implement

# Step 40 - bind_unary_tensor_methods (not yet solved)
# TODO: implement

# Step 41 - broadcasted (not yet solved)
# TODO: implement

# Step 42 - bind_binary_tensor_methods (not yet solved)
# TODO: implement

# Step 43 - bind_movement_tensor_methods (not yet solved)
# TODO: implement

# Step 44 - bind_reduce_tensor_methods (not yet solved)
# TODO: implement

# Step 45 - tensor_mean (not yet solved)
# TODO: implement

# Step 46 - tensor_transpose (not yet solved)
# TODO: implement

# Step 47 - tensor_matmul_2d (not yet solved)
# TODO: implement

# Step 48 - tensor_softmax (not yet solved)
# TODO: implement

# Step 49 - tensor_log_softmax (not yet solved)
# TODO: implement

# Step 50 - sparse_categorical_cross_entropy (not yet solved)
# TODO: implement

# Step 51 - Linear (not yet solved)
# TODO: implement

# Step 52 - MLP (not yet solved)
# TODO: implement

# Step 53 - sgd_step (not yet solved)
# TODO: implement

# Step 54 - zero_grad (not yet solved)
# TODO: implement

# Step 55 - make_toy_digit_dataset (not yet solved)
# TODO: implement

# Step 56 - accuracy (not yet solved)
# TODO: implement

# Step 57 - train_mlp (not yet solved)
# TODO: implement

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

