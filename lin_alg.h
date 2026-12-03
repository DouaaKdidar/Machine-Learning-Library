#include  <stdlib.h>

#include "arena.h"
#include "rand.h"

//rows major matrix 
typedef struct {
    u32 rows, cols; 
    
    f32* data;
} matrix; 

//represents a model flag
typedef enum
{
    MV_FLAG_NONE = 0,
    MV_FLAG_REQUIRES_GRAD = 1,
    MV_FLAG_PARAMETER = (1 << 1),
    MV_FLAG_INPUT = (1 << 2),
    MV_FLAG_OUTPUT = (1 << 3),
    MV_FLAG_DESIRED_OUTPUT = (1 << 4),
    MV_FLAG_COST = (1 << 5)
} model_flag_var;

//represents how the variable was created , ie which function created it
typedef enum {
    MV_OP_NULL = 0, 
    MV_OP_CREATE,

    MV_OP_RELU, 
    MV_OP_SOFTMAX, 

    _MV_OP_UNARY_START,
    _MV_OP_BINARY_START, 

    MV_OP_ADD, 
    MV_OP_SUB, 
    MV_OP_MATMUL, 
    MV_OP_CROSS_ENTROPY, 
} model_var_op; 

#define MODEL_VAR_MAX_INPUTS 2
//macro: given the op , resturns the number of inputs 
#define MV_NUM_INPUTS(op)  ((op)  , _MV_OP_UNARY_START ?  0  : ((op) < _MV_OP_BINARY_START)? 1 : 2)

//represents a model function 
typedef struct model_var {
    u32 flags;  
    u32 index;
    matrix* val; 
    matrix* grad;
    model_var_op op; 
    struct model_var* inputs[MODEL_VAR_MAX_INPUTS]; 
} model_var;

//represents the model program , ie computational graph 
typedef struct {
    model_var** vars; 
    u32 size; 
} model_program; 

typedef struct {
    matrix* train_images; 
    matrix* train_labels; 
    matrix* train_images; 
    matrix* test_labels; 

    u32 epochs; 
    u32 batch_size; 
    f32 learning_rate; 
} model_training_desc; 

//reprsents a model context 
typedef struct model_context {
    u32 num_vars; 

    matrix* input; 
    matrix* output; 
    matrix* desired_output; 
    matrix* cost;
    
    model_program forward_prog; 
    model_program cost_prog; 
} model_context;

model_var* mv_create(
    mem_arena* arena , model_context* model , u32 rows , u32 cols , u32 flags
); 

model_var* mv_relu(
  mem_arena* arena, model_context* model , model_var* input , u32 flags
);

model_var* mv_softmax(
  mem_arena* arena, model_context* model , model_var* input , u32 flags
); 

model_var* mv_add(
  mem_arena* arena, model_context* model , model_var* a , model_var* b , u32 flags
);

model_var* mv_sub(
  mem_arena* arena, model_context* model , model_var* a , model_var* b , u32 flags
);

model_var* mv_mul(
  mem_arena* arena, model_context* model , model_var* a , model_var* b , u32 flags
);
model_var* mv_cross_entropy(
  mem_arena* arena, model_context* model , model_var* p , model_var* q , u32 flags
);
model_program model_prog_create(
    mem_arena* arena, model_context* context , model_var* out_var);

void model_prog_compute(model_program* prog); 
void model_prog_compute_grads(model_program* prog); 

model_context* model_create(mem_arena* arena); 
void model_compile(mem_arena* arena , model_context* model); 
void model_feedforward(model_context* model, const model_training_desc* training_desc); 
void model_train(model_context* model , const model_training_desc* training_desc); 

matrix* mat_load(mem_arena* arena , u32 rows , u32 cols , const char* filename);  
//creates an allocates memory for a matrix 
matrix* mat_create(mem_arena* arena , u32 rows , u32 cols);
//clears a matrix 
void mat_clear(matrix* mat); 
//copies a matrix from src to dst
b32  mat_copy(matrix* dst, matrix* src); 
f32 mat_sum(matrix* mat ); 
void mat_fill(matrix* mat , f32 x ); 

/// @brief matrix arithmetic and mult-var calculus 
/// @param out result holding matrix 
/// @param a first operand 
/// @param b second operand 
/// @return the result of the arithmetic op 
b32 mat_add(matrix* out , const matrix* a , const matrix* b); 
b32 mat_sub(matrix* out , const matrix* a , const matrix* b); 
b32 mat_scale(matrix* mat , f32 scalar); 
b32 mat_mul(matrix* out , const matrix* a , const matrix* b,
            b8 zero_out , b8 transpose_a , b8 transpose_b);
b32 mat_relu(matrix* out , const matrix* in); 
b32 mat_softmax(matrix* out , const matrix* in); 
//p expected (label , true value) , q is the output of the current model 
b32 mat_cross_entropy(matrix* out , const matrix* p , const matrix* q); 
b32 mat_relu_add_grad(matrix* out , const matrix* in); 
b32 mat_softmax_add_gard(matrix* out , const matrix* softmax_out); 
//p expected (label , true value) , q is the output of the current model 
b32 mat_cross_entropy_add_grad(matrix* out , const matrix* p , const matrix* q); 

b32 check_same_dim(matrix* a , matrix* b); 


void  draw_mnist_digit(f32* data); 


