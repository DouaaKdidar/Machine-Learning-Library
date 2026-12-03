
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

//represents how the variable was created
typedef enum {
    MV_OP_NULL = 0, 
    MV_OP_CREATE,

    _MV_OP_RELU, 
    MV_OP_SOFTMAX, 

    _MV_OP_UNARY_START,
    _MV_OP_BINARY_START, 

    MV_OP_ADD, 
    MV_OP_SUB, 
    MV_OP_MATMUL, 
    MV_OP_CROSS_ENTROPY, 
} model_var_op; 

#define MODEL_VAR_MAX_INPUTS 2
#define MV_NUM_INPUTS(op)  ((op)  , _MV_OP_UNARY_START ?  0  : ((op) < _MV_OP_BINARY_START)? 1 : 2)

//represents a model function 
typedef struct{
    u32 flags, index;
    matrix* val , grad;
    
    model_var_op op ; 
    struct model_var* inputs[2]; 
} model_var; 

typedef struct {
    model_var** vars; 
    u32 size; 

}model_program; 

typedef struct {
    u32 num_vars; 

    matrix* input; 
    matrix* output ; 
    matrix* desired_output; 
    matrix* cost; 
}model_context; 


