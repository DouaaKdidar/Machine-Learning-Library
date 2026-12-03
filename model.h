#ifndef MODEL_H
#define MODEL_H

// autodiff computational graph (model_var / model_program) and the model built on it

#include "arena.h"
#include "lin_alg.h"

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

// ---- autodiff: graph construction ----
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

// ---- autodiff: graph execution ----
model_program model_prog_create(
    mem_arena* arena, model_context* context , model_var* out_var);

void model_prog_compute(model_program* prog);
void model_prog_compute_grads(model_program* prog);

// ---- model ----
model_context* model_create(mem_arena* arena);
void model_compile(mem_arena* arena , model_context* model);
void model_feedforward(model_context* model, const model_training_desc* training_desc);
void model_train(model_context* model , const model_training_desc* training_desc);

#endif
