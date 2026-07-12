#include  <stdlib.h>

#include "arena.h"
#include "rand.h"

//rows major matrix 
typedef struct {
    u32 rows, cols; 
    
    f32* data;
} matrix; 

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



