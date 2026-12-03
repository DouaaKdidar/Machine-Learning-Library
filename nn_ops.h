#ifndef NN_OPS_H
#define NN_OPS_H

// neural-network kernels on matrices: activations, losses and their gradients

#include "lin_alg.h"

b32 mat_relu(matrix* out , const matrix* in);
b32 mat_softmax(matrix* out , const matrix* in);
//p expected (label , true value) , q is the output of the current model
b32 mat_cross_entropy(matrix* out , const matrix* p , const matrix* q);

b32 mat_relu_add_grad(matrix* out , const matrix* in);
b32 mat_softmax_add_gard(matrix* out , const matrix* softmax_out);
//p expected (label , true value) , q is the output of the current model
b32 mat_cross_entropy_add_grad(matrix* out , const matrix* p , const matrix* q);

#endif
